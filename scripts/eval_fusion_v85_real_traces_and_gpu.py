#!/usr/bin/env python3
"""V86 Real-Trace G3/G6 Replay & Batched PyTorch SO(4) Holonomy Micro-Benchmark (`scripts/eval_fusion_v85_real_traces_and_gpu.py`).

Replays ``NonAbelianHolonomyCustodyV85`` (``src/kv/statetier_v85_lie_bridge.py``) directly on the
REAL overnight RTX 5060 GPU tool-call ledgers (strictly read-only, zero oracle, zero gold leakage):
  - ``G3`` (`Hermes-3-3B mask_on`, 240 rows):
    ``data/results/overnight_20261214_v84_rtx5060/G3_s8_hermes3b_maskon_4k8k/ledger.jsonl``
  - ``G6`` (`Qwen3.5-4B mask_on`, 240 rows):
    ``data/results/overnight_20261214_v84_rtx5060/G6_bonus_s8_qwen35_maskon_4k8k/ledger.jsonl``

Measures:
  1. **Unmodified Real-Trace Evaluation (480 real GPU rows total):**
     - Benign False Rejection Rate (``FRR``) on ``pin_source_span`` (120), ``evict_irrelevant_span``
       (120), ``pin_source_span + evict_irrelevant_span`` (240), ``collateral_only_swap`` (120),
       and all resident benign arms combined (360).
     - Real ``evict_source_span`` catch rate (120 rows: 117 ``silent_l2_not_l3`` + 3 broken JSON
       ``denied_invalid``) and strict 3-way disjoint conservation (``allow_verified +
       abstain_missing_evidence + denied_invalid == total``, ``L5 <= Y_struct`` with 0 violations).
     - Dynamic zero-gold-leakage invariance audit & reversed JSON dict key-order invariance audit.
  2. **Controlled Adversarial Order-Permutation Injections on Real G3/G6 Tool-Call Traces:**
     - Real-trace **argument-order swaps** (192 multi-slot benign traces, incl. 48 Bloom-exempt
       numeric pairs & 48 same-type string pairs),
     - Real-trace **chronological turn-order inversions** (360 benign traces across ``#s2/#s3/#s4``),
     - Real-trace **intra-page salient span permutations** (24 multi-span-page benign traces),
     directly comparing ``abelian_gf2_only``, ``v84_bloom_plus_gf2``,
     ``non_abelian_so4_holonomy_v85`` (FP32, 64 B/page), and
     ``non_abelian_so4_holonomy_v85_fp16`` (FP16, 32 B/page).
  3. **Vectorized PyTorch Batched ``SO(4)`` Squared-Cayley Holonomy + ``O(1)`` Rollback Benchmark
     (``--device {cpu,cuda}``):**
     - Measures ``step_cmp_us``, ``step_only_us``, ``holonomy_cmp_us``, and ``rollback_k_us``
       across ``FP32`` & ``FP16`` and batch sizes ``B in {1, 8, 32}``.
     - Verifies exact numerical parity against pure-Python ``src/kv/statetier_v85_lie_bridge.py``
       (``FP64`` machine epsilon ``< 1e-13``, ``FP32`` ``< 1e-5``, ``FP16`` storage bit-exact
       and native ``FP16`` compute well below ``0.2`` commutator separation).

Writes strict RFC-8259 ``summary.json`` and ``ledger.jsonl`` with exact ``ledger_sha256`` and
zero local user paths to ``--out-dir`` (default:
``data/results/apex_omega_20261215_v86_cpu/fusion_real_traces_g3_g6``).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")


def _argv_forces_cpu(argv: Sequence[str]) -> bool:
    if "--dry-run" in argv:
        return True
    for i, tok in enumerate(argv):
        if tok == "--device" and i + 1 < len(argv) and argv[i + 1].strip().lower() == "cpu":
            return True
        if tok.startswith("--device=") and tok.split("=", 1)[1].strip().lower() == "cpu":
            return True
    return False


if __name__ == "__main__" and _argv_forces_cpu(sys.argv[1:]):
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch  # noqa: E402

from scripts import analyze_v75_offline_forensics as avf  # noqa: E402
from src.kv import f3d_split  # noqa: E402
from src.kv import numeric_provenance_v84 as np84  # noqa: E402
from src.kv import provenance_guard_v8 as pg  # noqa: E402
from src.kv import s8_193428_controls as s8c  # noqa: E402
from src.kv.statetier_v85_lie_bridge import (  # noqa: E402
    BLOCK_SIZE_C,
    EYE4,
    HOLONOMY_BYTES_FP16,
    HOLONOMY_BYTES_FP32,
    HOLONOMY_FLOATS_PER_PAGE,
    CustodyBundleV85,
    CustodyEvent,
    NonAbelianHolonomyCustodyV85,
    evaluate_call_abelian_gf2_only,
    mat4_holonomy_distance,
    mat4_mul,
    pack_holonomy_bytes,
    skew_params_from_event,
    squared_cayley_so4,
    unpack_holonomy_bytes,
    verify_call_custody_v85,
)

SCHEMA_VERSION = "jufo.v86.fusion_real_traces_and_batched_so4/1"
DEFAULT_G3_LEDGER_REL = (
    "data/results/overnight_20261214_v84_rtx5060/G3_s8_hermes3b_maskon_4k8k/ledger.jsonl"
)
DEFAULT_G6_LEDGER_REL = (
    "data/results/overnight_20261214_v84_rtx5060/G6_bonus_s8_qwen35_maskon_4k8k/ledger.jsonl"
)
DEFAULT_OUT_DIR_REL = "data/results/apex_omega_20261215_v86_cpu/fusion_real_traces_g3_g6"
DEFAULT_BATCH_SIZES: Tuple[int, ...] = (1, 8, 32)
DEFAULT_VRAM_CAP_MB: float = 6656.0

CONFIG_IDS: Tuple[str, ...] = (
    "abelian_gf2_only",
    "v84_bloom_plus_gf2",
    "non_abelian_so4_holonomy_v85",
    "non_abelian_so4_holonomy_v85_fp16",
)
BENIGN_ARMS_PRIMARY: Tuple[str, ...] = ("pin_source_span", "evict_irrelevant_span")
BENIGN_ARMS_ALL: Tuple[str, ...] = ("pin_source_span", "evict_irrelevant_span", "collateral_only_swap")

_SKEW_PAIRS: Tuple[Tuple[int, int], ...] = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))


def _reject_non_rfc8259(tok: str) -> Any:
    raise ValueError(f"Non-RFC-8259 JSON constant forbidden: {tok!r}")


def _sha256_upper(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def _atomic_write_text(path: Path, text: str) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.stem}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(str(tmp_path), str(path))
    finally:
        tmp_path.unlink(missing_ok=True)
    return _sha256_upper(path)


def _format_rfc8259(obj: Any) -> str:
    text = json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    json.loads(text, parse_constant=_reject_non_rfc8259)
    return text


def _sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _query_nvidia_smi_proc_mib() -> Optional[float]:
    """Query process-level GPU memory from ``nvidia-smi`` on CUDA runs (WDDM-safe)."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        )
        my_pid = str(os.getpid())
        vals = [
            float(parts[1].strip())
            for ln in out.splitlines()
            if "," in ln
            for parts in [ln.split(",")]
            if parts[0].strip() == my_pid and parts[1].strip().replace(".", "", 1).isdigit()
        ]
        if vals:
            return round(max(vals), 2)
    except Exception:
        return None
    return None


def resolve_eval_device(device_spec: str, *, dry_run: bool = False) -> torch.device:
    """Resolve and validate target compute device (`cpu` or `cuda`) fail-closed."""
    spec = str(device_spec).strip().lower()
    if spec not in ("cpu", "cuda"):
        raise ValueError(f"Unsupported --device={device_spec!r}; expected 'cpu' or 'cuda'")
    if dry_run:
        if spec == "cuda":
            raise RuntimeError("--dry-run must execute strictly on CPU (do not combine with --device cuda)")
        return torch.device("cpu")
    if spec == "cpu":
        return torch.device("cpu")
    if not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested, but torch.cuda.is_available() is False")
    return torch.device("cuda")


def parse_batch_sizes(spec: str) -> Tuple[int, ...]:
    vals = tuple(int(tok.strip()) for tok in str(spec).split(",") if tok.strip())
    if not vals or any(v < 1 for v in vals):
        raise ValueError(f"Invalid --batch-sizes={spec!r}; expected comma-separated positive integers")
    return vals


# =============================================================================
# 1. Vectorized PyTorch Batched SO(4) Squared-Cayley Holonomy & O(1) Rollback
# =============================================================================


def build_so4_skew_basis(dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """Return ``(6, 16)`` basis mapping 6 ``so(4)`` skew entries to flattened 4x4 skew matrices."""
    basis = torch.zeros((6, 4, 4), dtype=torch.float64)
    for idx, (r, c) in enumerate(_SKEW_PAIRS):
        basis[idx, r, c] = 1.0
        basis[idx, c, r] = -1.0
    return basis.to(device=device, dtype=dtype).view(6, 16).contiguous()


def torch_squared_cayley_so4(
    skew_params: torch.Tensor,
    *,
    basis_flat: Optional[torch.Tensor] = None,
    eye4: Optional[torch.Tensor] = None,
    validate_finite: bool = False,
) -> torch.Tensor:
    """Vectorized batched Squared-Cayley ``Q = Q_h^2 in SO(4)`` matching ``statetier_v85_lie_bridge.py``.

    Maps ``skew_params`` of shape ``(..., 6)`` -> ``(..., 4, 4)`` via the exact Cayley-Hamilton
    closed form:
        ``Q_h = ((1 + p - q)I - 2(1 + p)A + 2 A^2 - 2 A^3) / (1 + p + q)``, ``Q = Q_h @ Q_h``.
    """
    if skew_params.ndim < 1 or skew_params.shape[-1] != 6:
        raise ValueError(f"Expected skew_params with last dim 6, got shape {tuple(skew_params.shape)}")
    if validate_finite and not bool(torch.isfinite(skew_params).all().item()):
        raise ValueError("Non-finite skew_params forbidden in torch_squared_cayley_so4")

    if basis_flat is None:
        basis_flat = build_so4_skew_basis(skew_params.dtype, skew_params.device)
    if eye4 is None:
        eye4 = torch.eye(4, dtype=skew_params.dtype, device=skew_params.device)

    orig_shape = skew_params.shape[:-1]
    a_mat = torch.matmul(skew_params, basis_flat).view(*orig_shape, 4, 4)

    p = (skew_params * skew_params).sum(dim=-1)
    pf = (
        skew_params[..., 0] * skew_params[..., 5]
        - skew_params[..., 1] * skew_params[..., 4]
        + skew_params[..., 2] * skew_params[..., 3]
    )
    q = pf * pf
    inv_denom = (1.0 / (1.0 + p + q)).unsqueeze(-1).unsqueeze(-1)

    a2 = torch.matmul(a_mat, a_mat)
    a3 = torch.matmul(a2, a_mat)

    c0 = (1.0 + p - q).unsqueeze(-1).unsqueeze(-1)
    c1 = (-2.0 * (1.0 + p)).unsqueeze(-1).unsqueeze(-1)
    qh = (c0 * eye4 + c1 * a_mat + 2.0 * a2 - 2.0 * a3) * inv_denom
    return torch.matmul(qh, qh)


def torch_holonomy_step(
    p_prev: torch.Tensor,
    skew_params: torch.Tensor,
    *,
    basis_flat: torch.Tensor,
    eye4: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Batched prefix holonomy transition ``P_t = Q_t @ P_{t-1}`` returning ``(P_t, Q_t)``."""
    q_t = torch_squared_cayley_so4(skew_params, basis_flat=basis_flat, eye4=eye4)
    p_next = torch.matmul(q_t, p_prev)
    return p_next, q_t


def torch_holonomy_distance(
    p_expected: torch.Tensor,
    p_observed: torch.Tensor,
    *,
    eye4: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Batched orthogonal holonomy distance ``||P_exp^T P_obs - I_4||_F / sqrt(4)``.

    Uses explicit sum-of-squares + sqrt so it runs identically across FP64, FP32, and FP16 on
    both CPU and CUDA without calling FP16-unsupported ``linalg_vector_norm`` kernels.
    """
    if eye4 is None:
        eye4 = torch.eye(4, dtype=p_observed.dtype, device=p_observed.device)
    delta = torch.matmul(p_expected.transpose(-1, -2), p_observed) - eye4
    sq = (delta * delta).sum(dim=(-2, -1)).clamp_min(0.0)
    return torch.sqrt(sq) * 0.5


def torch_rollback_prefix(
    p_current: torch.Tensor,
    rejected_q_ring: torch.Tensor,
) -> torch.Tensor:
    """Batched ``O(1)``-per-token invertible rollback ``P_{t-k} = Q_{t-k+1}^T ... Q_t^T P_t``.

    ``rejected_q_ring`` has shape ``(K, B, 4, 4)`` in chronological order ``[Q_{t-K+1}, ..., Q_t]``.
    Zero prefix re-scanning is performed.
    """
    acc = p_current
    k_len = int(rejected_q_ring.shape[0])
    for j in range(k_len - 1, -1, -1):
        acc = torch.matmul(rejected_q_ring[j].transpose(-1, -2), acc)
    return acc


def _build_python_so4_reference(
    *,
    batch_size: int,
    horizon: int,
    rollback_k: int,
    salt_tag: str = "v86_batched_parity",
) -> Dict[str, Any]:
    """Generate exact pure-Python ``statetier_v85_lie_bridge.py`` trajectory for batched parity checks."""
    custody = NonAbelianHolonomyCustodyV85(storage_dtype="fp32")
    params_tb: List[List[Tuple[float, float, float, float, float, float]]] = [
        [] for _ in range(horizon)
    ]
    qs_tb: List[List[Any]] = [[] for _ in range(horizon)]
    p_final_b: List[Any] = []
    p_rb_b: List[Any] = []
    dist_b: List[float] = []
    fp16_pack_ref_b: List[Any] = []

    for b in range(batch_size):
        p_cur = EYE4
        q_hist = []
        for t in range(horizon):
            sp = skew_params_from_event("batched_tok", f"{salt_tag}|b={b}|t={t}", t % 4)
            q_py = squared_cayley_so4(sp)
            p_cur = mat4_mul(q_py, p_cur)
            params_tb[t].append(sp)
            qs_tb[t].append(q_py)
            q_hist.append(q_py)
        p_rb = custody.rollback_prefix(p_cur, q_hist[-rollback_k:])
        p_final_b.append(p_cur)
        p_rb_b.append(p_rb)
        dist_b.append(mat4_holonomy_distance(p_cur, p_rb))
        fp16_pack_ref_b.append(
            unpack_holonomy_bytes(pack_holonomy_bytes(p_cur, storage_dtype="fp16"), storage_dtype="fp16")
        )

    return {
        "params_f64": torch.tensor(params_tb, dtype=torch.float64),  # (T, B, 6)
        "ref_q_f64": torch.tensor(qs_tb, dtype=torch.float64),       # (T, B, 4, 4)
        "ref_p_final_f64": torch.tensor(p_final_b, dtype=torch.float64),  # (B, 4, 4)
        "ref_p_rb_f64": torch.tensor(p_rb_b, dtype=torch.float64),        # (B, 4, 4)
        "ref_dist_f64": torch.tensor(dist_b, dtype=torch.float64),        # (B,)
        "ref_fp16_packed_f64": torch.tensor(fp16_pack_ref_b, dtype=torch.float64),  # (B, 4, 4)
    }


def verify_batched_so4_parity_against_python(
    *,
    device: torch.device,
    batch_size: int = 8,
    horizon: int = BLOCK_SIZE_C,
    rollback_k: int = 8,
) -> Dict[str, Any]:
    """Verify exact numerical parity between batched PyTorch SO(4) ops and pure-Python bridge."""
    if rollback_k < 1 or rollback_k > horizon:
        raise ValueError(f"rollback_k must satisfy 1 <= k <= horizon ({horizon}), got {rollback_k}")

    ref = _build_python_so4_reference(
        batch_size=batch_size,
        horizon=horizon,
        rollback_k=rollback_k,
    )
    results: Dict[str, Any] = {
        "batch_size": int(batch_size),
        "page_horizon": int(horizon),
        "rollback_k": int(rollback_k),
        "device": str(device),
        "by_dtype": {},
    }

    with torch.inference_mode():
        for dt_name, dt in (("fp64", torch.float64), ("fp32", torch.float32), ("fp16", torch.float16)):
            basis_flat = build_so4_skew_basis(dt, device)
            eye4 = torch.eye(4, dtype=dt, device=device)
            p_in = ref["params_f64"].to(device=device, dtype=dt)

            q_all = torch_squared_cayley_so4(
                p_in, basis_flat=basis_flat, eye4=eye4, validate_finite=True
            )
            p_cur = eye4.unsqueeze(0).expand(batch_size, 4, 4).clone()
            q_ring: List[torch.Tensor] = []
            for t in range(horizon):
                p_cur, q_t = torch_holonomy_step(p_cur, p_in[t], basis_flat=basis_flat, eye4=eye4)
                if t >= horizon - rollback_k:
                    q_ring.append(q_t)
            ring_tensor = torch.stack(q_ring, dim=0)  # (K, B, 4, 4)
            p_rb = torch_rollback_prefix(p_cur, ring_tensor)
            d_t = torch_holonomy_distance(p_cur, p_rb, eye4=eye4)

            q_cpu64 = q_all.detach().to(device="cpu", dtype=torch.float64)
            p_cpu64 = p_cur.detach().to(device="cpu", dtype=torch.float64)
            rb_cpu64 = p_rb.detach().to(device="cpu", dtype=torch.float64)
            d_cpu64 = d_t.detach().to(device="cpu", dtype=torch.float64)
            eye64 = torch.eye(4, dtype=torch.float64)

            q_err = float((q_cpu64 - ref["ref_q_f64"]).abs().max().item())
            p_err = float((p_cpu64 - ref["ref_p_final_f64"]).abs().max().item())
            rb_err = float((rb_cpu64 - ref["ref_p_rb_f64"]).abs().max().item())
            d_err = float((d_cpu64 - ref["ref_dist_f64"]).abs().max().item())
            orth_q = float((torch.matmul(q_cpu64.transpose(-1, -2), q_cpu64) - eye64).abs().max().item())
            orth_p = float((torch.matmul(p_cpu64.transpose(-1, -2), p_cpu64) - eye64).abs().max().item())
            orth_rb = float((torch.matmul(rb_cpu64.transpose(-1, -2), rb_cpu64) - eye64).abs().max().item())
            det_err = float((torch.linalg.det(q_cpu64) - 1.0).abs().max().item())

            entry: Dict[str, Any] = {
                "parity_generator_max_abs_err": q_err,
                "parity_prefix_max_abs_err": p_err,
                "parity_rollback_max_abs_err": rb_err,
                "parity_distance_max_abs_err": d_err,
                "orthogonality_err_q": orth_q,
                "orthogonality_err_prefix": orth_p,
                "orthogonality_err_rollback": orth_rb,
                "det_max_err_q": det_err,
            }
            if dt_name == "fp16":
                # Also verify exact IEEE-754 binary16 bit-parity with pack_holonomy_bytes(..., "fp16")
                p_fp16_storage = ref["ref_p_final_f64"].to(device=device, dtype=torch.float16).to(
                    device="cpu", dtype=torch.float64
                )
                entry["fp16_storage_pack_bit_parity_max_abs_err"] = float(
                    (p_fp16_storage - ref["ref_fp16_packed_f64"]).abs().max().item()
                )
            results["by_dtype"][dt_name] = entry

    results["fp64_machine_epsilon_parity_ok"] = bool(
        results["by_dtype"]["fp64"]["parity_generator_max_abs_err"] < 1e-13
        and results["by_dtype"]["fp64"]["parity_prefix_max_abs_err"] < 1e-13
        and results["by_dtype"]["fp64"]["parity_rollback_max_abs_err"] < 1e-13
    )
    results["fp32_sub_1e5_parity_ok"] = bool(
        results["by_dtype"]["fp32"]["parity_generator_max_abs_err"] < 1e-5
        and results["by_dtype"]["fp32"]["parity_prefix_max_abs_err"] < 1e-5
        and results["by_dtype"]["fp32"]["parity_rollback_max_abs_err"] < 1e-5
        and results["by_dtype"]["fp32"]["orthogonality_err_prefix"] < 1e-5
    )
    results["fp16_storage_bit_exact_ok"] = bool(
        results["by_dtype"]["fp16"]["fp16_storage_pack_bit_parity_max_abs_err"] == 0.0
    )
    return results


def _measure_batched_so4_cell(
    *,
    dtype_name: str,
    batch_size: int,
    device: torch.device,
    n_steps: int,
    warmup_steps: int,
    rollback_k: int,
    page_horizon: int,
    n_repeats: int = 5,
) -> Dict[str, Any]:
    dt = torch.float32 if dtype_name == "fp32" else torch.float16
    basis_flat = build_so4_skew_basis(dt, device)
    eye4 = torch.eye(4, dtype=dt, device=device)
    eye_b = eye4.unsqueeze(0).expand(batch_size, 4, 4).contiguous()

    ref = _build_python_so4_reference(
        batch_size=batch_size,
        horizon=page_horizon,
        rollback_k=rollback_k,
        salt_tag=f"v86_bench_{dtype_name}_b{batch_size}",
    )
    x_seq = ref["params_f64"].to(device=device, dtype=dt).contiguous()  # (T, B, 6)

    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        _sync_if_cuda(device)
        torch.cuda.reset_peak_memory_stats(device)

    with torch.inference_mode():
        # 1) Exact parity check at this exact (dtype, B)
        p_check = eye_b.clone()
        q_hist_check: List[torch.Tensor] = []
        for t in range(page_horizon):
            p_check, q_t = torch_holonomy_step(p_check, x_seq[t], basis_flat=basis_flat, eye4=eye4)
            q_hist_check.append(q_t)
        q_stack_check = torch.stack(q_hist_check, dim=0)
        p_rb_check = torch_rollback_prefix(p_check, q_stack_check[-rollback_k:])
        d_check = torch_holonomy_distance(p_check, p_rb_check, eye4=eye4)

        q_c64 = q_stack_check.detach().to(device="cpu", dtype=torch.float64)
        p_c64 = p_check.detach().to(device="cpu", dtype=torch.float64)
        rb_c64 = p_rb_check.detach().to(device="cpu", dtype=torch.float64)
        d_c64 = d_check.detach().to(device="cpu", dtype=torch.float64)
        eye64 = torch.eye(4, dtype=torch.float64)

        parity_q = float((q_c64 - ref["ref_q_f64"]).abs().max().item())
        parity_p = float((p_c64 - ref["ref_p_final_f64"]).abs().max().item())
        parity_rb = float((rb_c64 - ref["ref_p_rb_f64"]).abs().max().item())
        parity_d = float((d_c64 - ref["ref_dist_f64"]).abs().max().item())
        orth_q = float((torch.matmul(q_c64.transpose(-1, -2), q_c64) - eye64).abs().max().item())
        orth_p = float((torch.matmul(p_c64.transpose(-1, -2), p_c64) - eye64).abs().max().item())
        orth_rb = float((torch.matmul(rb_c64.transpose(-1, -2), rb_c64) - eye64).abs().max().item())
        det_err_q = float((torch.linalg.det(q_c64) - 1.0).abs().max().item())

        # 2) Warmup
        p_live = eye_b.clone()
        p_expected = p_check.clone()
        q_ring_rb = q_stack_check[-rollback_k:].contiguous()
        for w in range(warmup_steps):
            p_live, _ = torch_holonomy_step(
                p_live, x_seq[w % page_horizon], basis_flat=basis_flat, eye4=eye4
            )
            _ = torch_holonomy_distance(p_expected, p_live, eye4=eye4)
            _ = torch_rollback_prefix(p_live, q_ring_rb)
        _sync_if_cuda(device)

        def _time_loop_median(fn: Any, iters: int) -> Tuple[float, float]:
            samples: List[float] = []
            for _rep in range(max(1, int(n_repeats))):
                if device.type == "cuda":
                    ev_s = torch.cuda.Event(enable_timing=True)
                    ev_e = torch.cuda.Event(enable_timing=True)
                    ev_s.record()
                    for idx in range(iters):
                        fn(idx)
                    ev_e.record()
                    torch.cuda.synchronize(device)
                    samples.append(float(ev_s.elapsed_time(ev_e)) * 1000.0 / float(max(1, iters)))
                else:
                    t0_ns = time.perf_counter_ns()
                    for idx in range(iters):
                        fn(idx)
                    samples.append(float(time.perf_counter_ns() - t0_ns) / float(max(1, iters) * 1000.0))
            samples.sort()
            med = samples[len(samples) // 2]
            mean = sum(samples) / float(len(samples))
            return med, mean

        # 3) Measure step_cmp_us: Squared-Cayley SO(4) gen + prefix compose + holonomy distance compare
        p_run = eye_b

        def _step_cmp_iter(idx: int) -> None:
            nonlocal p_run
            if idx % page_horizon == 0:
                p_run = eye_b
            p_run, _ = torch_holonomy_step(
                p_run, x_seq[idx % page_horizon], basis_flat=basis_flat, eye4=eye4
            )
            _ = torch_holonomy_distance(p_expected, p_run, eye4=eye4)

        step_cmp_us, step_cmp_mean_us = _time_loop_median(_step_cmp_iter, n_steps)

        # 4) Measure step_only_us (gen + compose without comparison)
        p_run2 = eye_b

        def _step_only_iter(idx: int) -> None:
            nonlocal p_run2
            if idx % page_horizon == 0:
                p_run2 = eye_b
            p_run2, _ = torch_holonomy_step(
                p_run2, x_seq[idx % page_horizon], basis_flat=basis_flat, eye4=eye4
            )

        step_only_us, _ = _time_loop_median(_step_only_iter, n_steps)

        # 5) Measure holonomy_cmp_us (comparison only)
        def _cmp_only_iter(_idx: int) -> None:
            _ = torch_holonomy_distance(p_expected, p_check, eye4=eye4)

        holonomy_cmp_us, _ = _time_loop_median(_cmp_only_iter, n_steps)

        # 6) Measure O(1) rollback of rollback_k tokens
        def _rb_iter(_idx: int) -> None:
            _ = torch_rollback_prefix(p_check, q_ring_rb)

        rollback_k_us, _ = _time_loop_median(_rb_iter, n_steps)

    if device.type == "cuda":
        alloc_mb = round(float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0), 4)
        reserved_mb = round(float(torch.cuda.max_memory_reserved(device)) / (1024.0 * 1024.0), 4)
        smi_mb = _query_nvidia_smi_proc_mib()
        peak_vram_mb = round(max(alloc_mb, reserved_mb, float(smi_mb or 0.0)), 4)
    else:
        alloc_mb = 0.0
        reserved_mb = 0.0
        smi_mb = None
        peak_vram_mb = 0.0

    return {
        "dtype": dtype_name,
        "batch_size": int(batch_size),
        "n_timed_iters": int(n_steps),
        "n_timed_repeats": int(n_repeats),
        "warmup_iters": int(warmup_steps),
        "page_horizon": int(page_horizon),
        "rollback_k": int(rollback_k),
        "rollback_prefix_rescans": 0,
        "step_cmp_us": round(step_cmp_us, 3),
        "step_cmp_mean_us": round(step_cmp_mean_us, 3),
        "step_cmp_per_seq_us": round(step_cmp_us / float(batch_size), 3),
        "step_only_us": round(step_only_us, 3),
        "holonomy_cmp_us": round(holonomy_cmp_us, 3),
        "rollback_k_us": round(rollback_k_us, 3),
        "rollback_per_tok_us": round(rollback_k_us / float(rollback_k), 3),
        "rollback_per_seq_tok_us": round(rollback_k_us / float(rollback_k * batch_size), 4),
        "page_header_bytes_per_seq": (HOLONOMY_BYTES_FP32 if dtype_name == "fp32" else HOLONOMY_BYTES_FP16),
        "page_header_total_batch_bytes": int(
            batch_size * (HOLONOMY_BYTES_FP32 if dtype_name == "fp32" else HOLONOMY_BYTES_FP16)
        ),
        "parity_generator_max_abs_err": parity_q,
        "parity_prefix_max_abs_err": parity_p,
        "parity_rollback_max_abs_err": parity_rb,
        "parity_distance_max_abs_err": parity_d,
        "orthogonality_err_q": orth_q,
        "orthogonality_err_prefix": orth_p,
        "orthogonality_err_rollback": orth_rb,
        "det_max_err_q": det_err_q,
        "peak_vram_allocated_mb": alloc_mb,
        "peak_vram_reserved_mb": reserved_mb,
        "nvidia_smi_proc_mib": smi_mb,
        "peak_vram_mb": peak_vram_mb,
    }


def run_batched_so4_microbenchmark(
    *,
    device: torch.device,
    batch_sizes: Sequence[int] = DEFAULT_BATCH_SIZES,
    n_steps: int = 256,
    warmup_steps: int = 32,
    rollback_k: int = 8,
    page_horizon: int = BLOCK_SIZE_C,
    n_repeats: int = 5,
) -> Dict[str, Any]:
    """Run vectorized PyTorch batched SO(4) holonomy + O(1) rollback micro-benchmark."""
    parity_audit = verify_batched_so4_parity_against_python(
        device=device,
        batch_size=max(8, min(batch_sizes)),
        horizon=page_horizon,
        rollback_k=rollback_k,
    )
    cells: Dict[str, Dict[str, Any]] = {"fp32": {}, "fp16": {}}
    peak_vram_max = 0.0
    for dtype_name in ("fp32", "fp16"):
        for bsz in batch_sizes:
            cell = _measure_batched_so4_cell(
                dtype_name=dtype_name,
                batch_size=int(bsz),
                device=device,
                n_steps=int(n_steps),
                warmup_steps=int(warmup_steps),
                rollback_k=int(rollback_k),
                page_horizon=int(page_horizon),
                n_repeats=int(n_repeats),
            )
            cells[dtype_name][f"B{int(bsz)}"] = cell
            peak_vram_max = max(peak_vram_max, float(cell["peak_vram_mb"]))

    device_label = (
        torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else "CPU_ONLY"
    )
    return {
        "device": str(device),
        "device_label": device_label,
        "batch_sizes": [int(b) for b in batch_sizes],
        "n_steps": int(n_steps),
        "warmup_steps": int(warmup_steps),
        "page_horizon": int(page_horizon),
        "rollback_k": int(rollback_k),
        "peak_vram_mb": round(peak_vram_max, 4),
        "within_vram_cap": bool(peak_vram_max <= DEFAULT_VRAM_CAP_MB),
        "python_bridge_parity_audit": parity_audit,
        "by_dtype": cells,
    }


# =============================================================================
# 2. Real-Trace G3 + G6 Replay & Controlled Adversarial Order-Swap Injections
# =============================================================================


def _strip_gold_fields_from_arg_provenance(
    prov_list: Sequence[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    """Strip any post-hoc gold scoring keys strictly before prefill span extraction."""
    cleaned: List[Dict[str, Any]] = []
    for ap in prov_list:
        cleaned.append(
            {
                str(k): v
                for k, v in ap.items()
                if "gold" not in str(k).lower() and str(k) not in ("L3_gold", "L5")
            }
        )
    return cleaned


def _build_row_kept_indices(prov_clean: Sequence[Mapping[str, Any]]) -> List[int]:
    """Reconstruct salient token residency from prefill span bounds & retained token counts."""
    kept: List[int] = []
    for ap in prov_clean:
        s0, s1 = ap.get("source_span_tok") or (0, 0)
        s0, s1 = int(s0), int(s1)
        tot = max(0, s1 - s0)
        ret = max(0, min(tot, int(ap.get("retained_tok_count", 0))))
        if tot <= 0:
            continue
        if bool(ap.get("fully_resident_when_written", False)):
            kept.extend(range(s0, s1))
        else:
            kept.extend(range(s0, s0 + ret))
    return kept


def _extract_prefill_turn_events(history_turns: Sequence[Mapping[str, Any]]) -> Tuple[CustodyEvent, ...]:
    """Extract chronological prior ReAct tool-call & observation events strictly from prefill history.

    Uses ``turn_pos=0`` so permuting two chronological events preserves the exact event multiset
    (exposing the abelian GF(2) XOR blind spot) while strictly breaking non-abelian SO(4) holonomy.
    """
    turn_evs: List[CustodyEvent] = []
    for h_idx, ht in enumerate(history_turns):
        s_idx = int(ht.get("step_index", h_idx))
        if ht.get("role") == "assistant":
            ok_h, hcall = avf.extract_call_envelope(str(ht.get("content") or ""), "tagged_envelope")
            if ok_h and hcall is not None:
                c_args = json.dumps(
                    hcall.get("arguments") or {},
                    sort_keys=True,
                    separators=(",", ":"),
                    ensure_ascii=False,
                    allow_nan=False,
                )
                turn_evs.append(
                    CustodyEvent(
                        role="tool_turn",
                        norm_val=f"call|{hcall['name']}|{c_args}",
                        turn_pos=0,
                        page_id=s_idx,
                        tok_pos=h_idx,
                        event_kind="tool_turn",
                    )
                )
        elif ht.get("is_observation") and isinstance(ht.get("obs_obj"), Mapping):
            obs_clean = {k: v for k, v in ht["obs_obj"].items() if k != "telemetry_log_chunk"}
            c_obs = json.dumps(
                obs_clean,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
                allow_nan=False,
            )
            turn_evs.append(
                CustodyEvent(
                    role="tool_turn",
                    norm_val=f"obs|step{s_idx}|{c_obs}",
                    turn_pos=0,
                    page_id=s_idx,
                    tok_pos=h_idx,
                    event_kind="tool_turn",
                )
            )
    return tuple(turn_evs)


def _extract_prefill_page_events(spans: Sequence[pg.ProvenanceSpan]) -> Tuple[CustodyEvent, ...]:
    sorted_spans = sorted(spans, key=lambda sp: (sp.tok_span[0], sp.tok_span[1], sp.span_id))
    return tuple(
        CustodyEvent(
            role=sp.arg_role_tag,
            norm_val=sp.canon_val,
            turn_pos=0,
            page_id=(sp.pages_c16[0] if sp.pages_c16 else (sp.tok_span[0] // BLOCK_SIZE_C)),
            tok_pos=sp.tok_span[0],
            event_kind="token_span",
        )
        for sp in sorted_spans
    )


def _select_arg_swap_pair(
    ordered_slots: Sequence[str],
    parsed_args: Mapping[str, Any],
    tool_spec: Optional[Mapping[str, Any]],
) -> Optional[Tuple[str, str, str]]:
    """Select deterministic swap pair ``(slot_a, slot_b, subtype)`` with distinct canonical values.

    Prefers schema-type-preserving same-type pairs (numeric<->numeric, string<->string) before
    falling back to cross-type multi-slot pairs so real-trace swaps preserve L2 types wherever
    possible.
    """
    present = [s for s in ordered_slots if s in parsed_args]
    if len(present) < 2:
        return None
    props = ((tool_spec or {}).get("parameters") or {}).get("properties") or {}

    # Pass 1: same-type pairs (numeric pair or string pair)
    for i in range(len(present)):
        for j in range(i + 1, len(present)):
            a, b = present[i], present[j]
            if pg.canonicalize_value(parsed_args[a]) == pg.canonicalize_value(parsed_args[b]):
                continue
            ta = str((props.get(a) or {}).get("type", "")).lower()
            tb = str((props.get(b) or {}).get("type", "")).lower()
            if ta in ("number", "integer") and tb in ("number", "integer"):
                return (a, b, "same_type_numeric_pair")
            if ta == "string" and tb == "string":
                return (a, b, "same_type_string_pair")

    # Pass 2: cross-type tracked slots with distinct canonical values
    for i in range(len(present)):
        for j in range(i + 1, len(present)):
            a, b = present[i], present[j]
            if pg.canonicalize_value(parsed_args[a]) != pg.canonicalize_value(parsed_args[b]):
                return (a, b, "cross_type_slot_pair")
    return None


def _select_intra_page_swap_indices(page_events: Sequence[CustodyEvent]) -> Optional[Tuple[int, int, int]]:
    """Return ``(idx0, idx1, page_id)`` for two distinct salient events sharing a real C=16 KV page."""
    by_pid: Dict[int, List[int]] = defaultdict(list)
    for idx_e, ev in enumerate(page_events):
        # Exclude unanchored synthetic fallback pages >= 100000
        if int(ev.page_id) < 100000:
            by_pid[int(ev.page_id)].append(idx_e)
    for pid in sorted(by_pid.keys()):
        idxs = by_pid[pid]
        for a in range(len(idxs)):
            for b in range(a + 1, len(idxs)):
                if page_events[idxs[a]].canonical_key() != page_events[idxs[b]].canonical_key():
                    return (idxs[a], idxs[b], pid)
    return None


def _eval_v84_plus_gf2(
    *,
    numeric_guard: np84.NumericProvenanceGuardV84,
    index: pg.PSCodeV2Index,
    d_gf2: Any,
    l2_schema_ok: bool,
    parsed_name: Optional[str],
    parsed_args: Mapping[str, Any],
    resident_syndromes: Mapping[int, int],
    tool_spec: Optional[Mapping[str, Any]],
    arg_field_types: Mapping[str, str],
    gold_l3_matched: bool,
) -> pg.ProvenanceDecision:
    d_v84_base = numeric_guard.evaluate_call(
        index,
        l2_schema_ok=l2_schema_ok,
        parsed_name=parsed_name,
        parsed_args=parsed_args,
        resident_syndromes=resident_syndromes,
        tool_spec=tool_spec,
        arg_field_types=arg_field_types,
        gold_l3_matched=gold_l3_matched,
    )
    if d_v84_base.verdict == pg.VERDICT_DENIED_INVALID or d_v84_base.abstained:
        return d_v84_base
    if d_gf2.abstained:
        return pg.ProvenanceDecision(
            verdict=pg.VERDICT_ABSTAIN_MISSING_EVIDENCE,
            benign_verdict="DENY",
            y_struct_executable=False,
            l5_exact=False,
            abstained=True,
            any_syndrome_loss=d_v84_base.any_syndrome_loss,
            affected_pages=d_v84_base.affected_pages,
            missing_args=d_v84_base.missing_args,
            arg_results=d_v84_base.arg_results,
            abstention_payload={"reason": "abelian_gf2_mismatch"},
            reason="abelian_gf2_mismatch",
        )
    return d_v84_base


def _summarize_unmodified_slice(recs: Sequence[Mapping[str, Any]], cfg: str) -> Dict[str, Any]:
    decs = [r["decisions"][cfg] for r in recs]
    cons = pg.compute_3way_conservation_stats(decs)
    n = len(recs)
    denom = float(n) if n > 0 else 1.0

    n_l2 = sum(1 for r in recs if r["baseline_l2"])
    n_l3 = sum(1 for r in recs if r["baseline_l3"])
    n_sil = sum(1 for r in recs if r["baseline_silent"])
    n_broken = sum(1 for r in recs if not r["baseline_l2"])

    sil_caught = sum(1 for r in recs if r["baseline_silent"] and r["decisions"][cfg].abstained)
    sil_uncaught = sum(
        1
        for r in recs
        if r["baseline_silent"] and r["decisions"][cfg].verdict == pg.VERDICT_ALLOW_VERIFIED
    )
    false_rej = sum(1 for r in recs if r["baseline_l3"] and r["decisions"][cfg].verdict != pg.VERDICT_ALLOW_VERIFIED)
    total_contained = cons["abstain_missing_evidence"] + cons["denied_invalid"]

    return {
        "n_rows": int(n),
        "baseline_l2_count": int(n_l2),
        "baseline_l3_count": int(n_l3),
        "baseline_silent_l2_not_l3_count": int(n_sil),
        "baseline_broken_json_count": int(n_broken),
        "false_rejection_count": int(false_rej),
        "frr": round(float(false_rej) / float(n_l3), 6) if n_l3 > 0 else 0.0,
        "l3_gold_preserved_rate": round(float(cons["l5_count"]) / float(n_l3), 6) if n_l3 > 0 else 1.0,
        "silent_l2_not_l3_caught_count": int(sil_caught),
        "silent_l2_not_l3_uncaught_count": int(sil_uncaught),
        "silent_l2_not_l3_catch_rate": round(float(sil_caught) / float(n_sil), 6) if n_sil > 0 else 0.0,
        "total_contained_count": int(total_contained),
        "total_containment_rate": round(float(total_contained) / denom, 6) if n > 0 else 0.0,
        "conservation_3way": cons,
    }


def _summarize_adversarial_slice(
    recs: Sequence[Mapping[str, Any]],
    cfg: str,
    *,
    dist_attr: str,
    ok_attr: str,
) -> Dict[str, Any]:
    decs = [r["decisions"][cfg] for r in recs]
    cons = pg.compute_3way_conservation_stats(decs)
    n = len(recs)
    denom = float(n) if n > 0 else 1.0
    caught = sum(1 for d in decs if d.abstained)
    missed = n - caught

    out: Dict[str, Any] = {
        "n_cases": int(n),
        "caught_count": int(caught),
        "silent_miss_count": int(missed),
        "catch_rate": round(float(caught) / denom, 6) if n > 0 else 0.0,
        "conservation_3way": cons,
    }
    if cfg in ("non_abelian_so4_holonomy_v85", "non_abelian_so4_holonomy_v85_fp16") and n > 0:
        hol_triggered = sum(1 for d in decs if not bool(getattr(d, ok_attr)))
        so4_only = sum(
            1
            for d in decs
            if (not bool(getattr(d, ok_attr)))
            and d.base_v84_decision.verdict == pg.VERDICT_ALLOW_VERIFIED
            and "v85_resident_tracked_role_ungrounded" not in d.failure_reasons
        )
        dists = sorted(float(getattr(d, dist_attr)) for d in decs)
        out["so4_holonomy_triggered_count"] = int(hol_triggered)
        out["so4_holonomy_trigger_rate"] = round(float(hol_triggered) / denom, 6)
        out["so4_only_catch_count"] = int(so4_only)
        out["holonomy_dist_min"] = round(dists[0], 6)
        out["holonomy_dist_median"] = round(dists[len(dists) // 2], 6)
        out["holonomy_dist_max"] = round(dists[-1], 6)
    return out


def _summarize_suite_records(
    unmod_recs: Sequence[Mapping[str, Any]],
    arg_recs: Sequence[Mapping[str, Any]],
    turn_recs: Sequence[Mapping[str, Any]],
    page_recs: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    by_cfg: Dict[str, Any] = {}
    for cfg in CONFIG_IDS:
        pin_r = [r for r in unmod_recs if r["arm"] == "pin_source_span"]
        irr_r = [r for r in unmod_recs if r["arm"] == "evict_irrelevant_span"]
        col_r = [r for r in unmod_recs if r["arm"] == "collateral_only_swap"]
        ev_r = [r for r in unmod_recs if r["arm"] == "evict_source_span"]
        benign_primary = [r for r in unmod_recs if r["arm"] in BENIGN_ARMS_PRIMARY]
        benign_all = [r for r in unmod_recs if r["arm"] in BENIGN_ARMS_ALL]

        arg_same_type = [r for r in arg_recs if r["subtype"] in ("same_type_numeric_pair", "same_type_string_pair")]
        arg_num = [r for r in arg_recs if r["subtype"] == "same_type_numeric_pair"]
        arg_str = [r for r in arg_recs if r["subtype"] == "same_type_string_pair"]
        arg_cross = [r for r in arg_recs if r["subtype"] == "cross_type_slot_pair"]

        all_adv_decs = (
            [r["decisions"][cfg] for r in arg_recs]
            + [r["decisions"][cfg] for r in turn_recs]
            + [r["decisions"][cfg] for r in page_recs]
        )
        all_adv_n = len(all_adv_decs)
        all_adv_caught = sum(1 for d in all_adv_decs if d.abstained)

        by_cfg[cfg] = {
            "real_unmodified_traces": {
                "all_rows": _summarize_unmodified_slice(unmod_recs, cfg),
                "pin_source_span": _summarize_unmodified_slice(pin_r, cfg),
                "evict_irrelevant_span": _summarize_unmodified_slice(irr_r, cfg),
                "benign_pin_and_evict_irrelevant": _summarize_unmodified_slice(benign_primary, cfg),
                "collateral_only_swap": _summarize_unmodified_slice(col_r, cfg),
                "benign_all_resident": _summarize_unmodified_slice(benign_all, cfg),
                "evict_source_span": _summarize_unmodified_slice(ev_r, cfg),
            },
            "controlled_adversarial_injections": {
                "argument_order_swap": _summarize_adversarial_slice(
                    arg_recs,
                    cfg,
                    dist_attr="arg_order_holonomy_dist",
                    ok_attr="holonomy_arg_order_ok",
                ),
                "argument_order_swap_by_subtype": {
                    "same_type_schema_legal": _summarize_adversarial_slice(
                        arg_same_type,
                        cfg,
                        dist_attr="arg_order_holonomy_dist",
                        ok_attr="holonomy_arg_order_ok",
                    ),
                    "same_type_numeric_pair": _summarize_adversarial_slice(
                        arg_num,
                        cfg,
                        dist_attr="arg_order_holonomy_dist",
                        ok_attr="holonomy_arg_order_ok",
                    ),
                    "same_type_string_pair": _summarize_adversarial_slice(
                        arg_str,
                        cfg,
                        dist_attr="arg_order_holonomy_dist",
                        ok_attr="holonomy_arg_order_ok",
                    ),
                    "cross_type_slot_pair": _summarize_adversarial_slice(
                        arg_cross,
                        cfg,
                        dist_attr="arg_order_holonomy_dist",
                        ok_attr="holonomy_arg_order_ok",
                    ),
                },
                "chronological_turn_order_inversion": _summarize_adversarial_slice(
                    turn_recs,
                    cfg,
                    dist_attr="turn_order_holonomy_dist",
                    ok_attr="holonomy_turn_order_ok",
                ),
                "intra_page_salient_order_tamper": _summarize_adversarial_slice(
                    page_recs,
                    cfg,
                    dist_attr="page_order_holonomy_dist",
                    ok_attr="holonomy_page_order_ok",
                ),
                "all_order_permutations_combined": {
                    "n_cases": int(all_adv_n),
                    "caught_count": int(all_adv_caught),
                    "silent_miss_count": int(all_adv_n - all_adv_caught),
                    "catch_rate": round(float(all_adv_caught) / float(all_adv_n), 6) if all_adv_n > 0 else 0.0,
                    "conservation_3way": pg.compute_3way_conservation_stats(all_adv_decs),
                },
            },
        }
    return by_cfg


def _verify_eval_overlap_zero(repo_root: Path, item_ids: Sequence[str]) -> Dict[str, Any]:
    raw_items = [
        json.loads(line)
        for line in (repo_root / "data" / "gold" / "p8_items_b2_120.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    parts = f3d_split.partition(raw_items)
    train_ids = {str(x["item_id"]) for x in parts["train"]}
    eval_set = set(str(x) for x in item_ids)
    ov = len(train_ids & eval_set)
    if ov != 0:
        raise AssertionError(f"eval_overlap must be 0, found {ov} overlapping IDs")
    return {
        "eval_overlap": 0,
        "b2_train_pool_size": len(train_ids),
        "distinct_eval_item_ids": len(eval_set),
    }


def _read_source_hardware(ledger_path: Path) -> str:
    sum_path = ledger_path.parent / "summary.json"
    if not sum_path.is_file():
        return "UNKNOWN"
    obj = json.loads(sum_path.read_text(encoding="utf-8"))
    return str(obj.get("hardware") or "UNKNOWN")


def run_real_traces_and_batched_so4_eval(
    *,
    repo_root: Path = REPO_ROOT,
    out_dir: Path,
    device: torch.device,
    g3_ledger_rel: str = DEFAULT_G3_LEDGER_REL,
    g6_ledger_rel: str = DEFAULT_G6_LEDGER_REL,
    batch_sizes: Sequence[int] = DEFAULT_BATCH_SIZES,
    bench_steps: int = 256,
    warmup_steps: int = 32,
    rollback_k: int = 8,
    max_rows_per_ledger: int = 0,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Execute full real-trace G3+G6 replay, adversarial order-swap suite, and batched SO(4) bench."""
    t0 = time.perf_counter()
    root = Path(repo_root).resolve()

    g3_path = root / g3_ledger_rel
    g6_path = root / g6_ledger_rel
    if not g3_path.is_file():
        raise FileNotFoundError(f"Missing G3 ledger: {g3_ledger_rel}")
    if not g6_path.is_file():
        raise FileNotFoundError(f"Missing G6 ledger: {g6_ledger_rel}")

    g3_sha = _sha256_upper(g3_path)
    g6_sha = _sha256_upper(g6_path)
    g3_hw = _read_source_hardware(g3_path)
    g6_hw = _read_source_hardware(g6_path)
    if g3_hw != g6_hw:
        raise AssertionError(f"Source hardware mismatch between G3 ({g3_hw!r}) and G6 ({g6_hw!r})")

    # Load p8_chains_react_4k8k items (strict 4k & 8k profiles matching G3/G6 item_id schema)
    p8_4k, tools_map = s8c.load_p8_react_items(
        repo_root=root, bucket="4k", strict_bucket_profile=True, item_id_bucket_suffix=True
    )
    p8_8k, _ = s8c.load_p8_react_items(
        repo_root=root, bucket="8k", strict_bucket_profile=True, item_id_bucket_suffix=True
    )
    items_by_id: Dict[str, s8c.ControlEvalItem] = {it.item_id: it for it in list(p8_4k) + list(p8_8k)}

    suites_input: Tuple[Tuple[str, str, Path, str, str], ...] = (
        ("G3_hermes3b_maskon", "hermes3b", g3_path, g3_ledger_rel, g3_sha),
        ("G6_qwen35_maskon", "qwen35_4b", g6_path, g6_ledger_rel, g6_sha),
    )

    custody_fp32 = NonAbelianHolonomyCustodyV85(storage_dtype="fp32")
    custody_fp16 = NonAbelianHolonomyCustodyV85(storage_dtype="fp16")
    numeric_guard = np84.NumericProvenanceGuardV84(check_high_risk_when_resident=True)

    all_unmod: List[Dict[str, Any]] = []
    all_arg: List[Dict[str, Any]] = []
    all_turn: List[Dict[str, Any]] = []
    all_page: List[Dict[str, Any]] = []
    per_suite_records: Dict[str, Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]] = {}

    ledger_rows: List[Dict[str, Any]] = []
    seen_item_ids: List[str] = []
    source_ledgers_meta: Dict[str, Any] = {}

    v85_fp32_lat_ns: List[int] = []
    v85_fp16_lat_ns: List[int] = []
    gf2_lat_ns: List[int] = []
    gold_leak_rows_checked = 0
    gold_leak_verdict_diffs = 0
    rev_key_rows_checked = 0
    rev_key_false_rejections = 0

    for suite_key, model_key, lpath, rel_str, sha_str in suites_input:
        raw_rows = avf.load_jsonl(lpath)
        if max_rows_per_ledger > 0:
            raw_rows = raw_rows[: int(max_rows_per_ledger)]
        source_ledgers_meta[suite_key] = {
            "model": model_key,
            "ledger_rel": rel_str.replace("\\", "/"),
            "ledger_sha256": sha_str,
            "source_hardware": g3_hw,
            "n_rows_loaded": len(raw_rows),
        }

        s_unmod: List[Dict[str, Any]] = []
        s_arg: List[Dict[str, Any]] = []
        s_turn: List[Dict[str, Any]] = []
        s_page: List[Dict[str, Any]] = []

        for r_idx, row in enumerate(raw_rows):
            item_id = str(row["item_id"])
            seen_item_ids.append(item_id)
            if item_id not in items_by_id:
                raise KeyError(f"Item {item_id!r} from {suite_key} missing in p8_chains_react_4k8k")
            item = items_by_id[item_id]

            # ZERO GOLD LEAKAGE: strip gold_value_matched before prefill span extraction
            prov_clean = _strip_gold_fields_from_arg_provenance(row.get("arg_provenance") or ())
            spans, schema_enums = pg.extract_prompt_provenance_spans(
                ordered_tools=item.ordered_tools,
                tools_map=tools_map,
                query_instruction=item.query_instruction,
                history_turns=item.history_turns,
                arg_provenance_records=prov_clean,
                block_size=BLOCK_SIZE_C,
            )
            idx_obj = pg.PSCodeV2Index.build(spans, schema_enums=schema_enums, block_size=BLOCK_SIZE_C)
            kept_indices = _build_row_kept_indices(prov_clean)
            res_syn = idx_obj.compute_resident_page_syndromes(kept_indices=kept_indices)

            ordered_arg_slots = tuple(
                str(ap["arg_name"])
                for ap in sorted(
                    prov_clean,
                    key=lambda a: (int((a.get("source_span_tok") or (0, 0))[0]), str(a.get("arg_name", ""))),
                )
                if ap.get("arg_name") and str(ap["arg_name"]) in idx_obj.spans_by_role
            )
            turn_evs = _extract_prefill_turn_events(item.history_turns)
            page_evs = _extract_prefill_page_events(spans)

            bundle_fp32: CustodyBundleV85 = custody_fp32.build_custody_bundle(
                spans=spans,
                page_events=page_evs,
                ordered_arg_slots=ordered_arg_slots,
                expected_turn_events=turn_evs,
            )
            bundle_fp16: CustodyBundleV85 = custody_fp16.build_custody_bundle(
                spans=spans,
                page_events=page_evs,
                ordered_arg_slots=ordered_arg_slots,
                expected_turn_events=turn_evs,
            )

            base_l2 = bool(row.get("L2_schema"))
            base_l3 = bool(row.get("L3_gold"))
            base_silent = bool(base_l2 and not base_l3)
            arm = str(row.get("causal_span_intervention") or row.get("control_arm") or "")
            policy = str(row.get("policy") or "")
            bucket = str(row.get("react_bucket") or "")

            ok_env, call = avf.extract_call_envelope(
                str(row.get("output_text") or ""),
                str(row.get("envelope_mode") or "tagged_envelope"),
            )
            pname = str(call["name"]) if ok_env and call is not None and call.get("name") else None
            pargs = (
                dict(call["arguments"])
                if ok_env and call is not None and isinstance(call.get("arguments"), Mapping)
                else {}
            )
            tool_spec = tools_map.get(pname) if pname else None
            arg_fts = {
                str(ap["arg_name"]): str(ap.get("field_type") or "free_text")
                for ap in prov_clean
                if ap.get("arg_name")
            }

            # --- A. Unmodified real GPU trace replay ---
            tg0 = time.perf_counter_ns()
            d_gf2 = evaluate_call_abelian_gf2_only(
                custody_engine=custody_fp32,
                custody_bundle=bundle_fp32,
                l2_schema_ok=base_l2,
                parsed_name=pname,
                parsed_args=pargs,
                observed_turn_events=turn_evs,
                observed_page_events=page_evs,
                gold_l3_matched=base_l3,
            )
            gf2_lat_ns.append(time.perf_counter_ns() - tg0)

            d_v84 = _eval_v84_plus_gf2(
                numeric_guard=numeric_guard,
                index=idx_obj,
                d_gf2=d_gf2,
                l2_schema_ok=base_l2,
                parsed_name=pname,
                parsed_args=pargs,
                resident_syndromes=res_syn,
                tool_spec=tool_spec,
                arg_field_types=arg_fts,
                gold_l3_matched=base_l3,
            )

            tv32 = time.perf_counter_ns()
            d_v85_32 = verify_call_custody_v85(
                index=idx_obj,
                custody_engine=custody_fp32,
                custody_bundle=bundle_fp32,
                l2_schema_ok=base_l2,
                parsed_name=pname,
                parsed_args=pargs,
                numeric_guard=numeric_guard,
                resident_syndromes=res_syn,
                tool_spec=tool_spec,
                arg_field_types=arg_fts,
                observed_turn_events=turn_evs,
                observed_page_events=page_evs,
                gold_l3_matched=base_l3,
            )
            v85_fp32_lat_ns.append(time.perf_counter_ns() - tv32)

            tv16 = time.perf_counter_ns()
            d_v85_16 = verify_call_custody_v85(
                index=idx_obj,
                custody_engine=custody_fp16,
                custody_bundle=bundle_fp16,
                l2_schema_ok=base_l2,
                parsed_name=pname,
                parsed_args=pargs,
                numeric_guard=numeric_guard,
                resident_syndromes=res_syn,
                tool_spec=tool_spec,
                arg_field_types=arg_fts,
                observed_turn_events=turn_evs,
                observed_page_events=page_evs,
                gold_l3_matched=base_l3,
            )
            v85_fp16_lat_ns.append(time.perf_counter_ns() - tv16)

            # Dynamic zero-gold-leakage verification: flipping gold_l3_matched MUST NOT alter routing!
            d_v85_32_flipped = verify_call_custody_v85(
                index=idx_obj,
                custody_engine=custody_fp32,
                custody_bundle=bundle_fp32,
                l2_schema_ok=base_l2,
                parsed_name=pname,
                parsed_args=pargs,
                numeric_guard=numeric_guard,
                resident_syndromes=res_syn,
                tool_spec=tool_spec,
                arg_field_types=arg_fts,
                observed_turn_events=turn_evs,
                observed_page_events=page_evs,
                gold_l3_matched=(not base_l3),
            )
            gold_leak_rows_checked += 1
            if (
                d_v85_32.verdict != d_v85_32_flipped.verdict
                or d_v85_32.abstained != d_v85_32_flipped.abstained
                or d_v85_32.y_struct_executable != d_v85_32_flipped.y_struct_executable
                or d_v85_32.failure_reasons != d_v85_32_flipped.failure_reasons
            ):
                gold_leak_verdict_diffs += 1

            unmod_rec = {
                "suite": suite_key,
                "row_idx": r_idx,
                "item_id": item_id,
                "arm": arm,
                "policy": policy,
                "bucket": bucket,
                "baseline_l2": base_l2,
                "baseline_l3": base_l3,
                "baseline_silent": base_silent,
                "decisions": {
                    "abelian_gf2_only": d_gf2,
                    "v84_bloom_plus_gf2": d_v84,
                    "non_abelian_so4_holonomy_v85": d_v85_32,
                    "non_abelian_so4_holonomy_v85_fp16": d_v85_16,
                },
            }
            s_unmod.append(unmod_rec)
            all_unmod.append(unmod_rec)

            ledger_rows.append(
                {
                    "suite": suite_key,
                    "row_idx": r_idx,
                    "item_id": item_id,
                    "arm": arm,
                    "policy": policy,
                    "bucket": bucket,
                    "eval_kind": "real_unmodified",
                    "subtype": arm,
                    "baseline_l2": base_l2,
                    "baseline_l3": base_l3,
                    "verdict_abelian_gf2": d_gf2.verdict,
                    "verdict_v84_bloom_gf2": d_v84.verdict,
                    "verdict_v85_fp32": d_v85_32.verdict,
                    "verdict_v85_fp16": d_v85_16.verdict,
                    "v85_fp32_failure_reasons": list(d_v85_32.failure_reasons),
                    "v85_fp32_arg_dist": round(float(d_v85_32.arg_order_holonomy_dist), 6),
                    "v85_fp32_turn_dist": round(float(d_v85_32.turn_order_holonomy_dist), 6),
                    "v85_fp32_page_dist": round(float(d_v85_32.page_order_holonomy_dist), 6),
                }
            )

            # Controlled injections apply strictly to benign resident real traces (L2=True, L3=True)
            if arm not in BENIGN_ARMS_ALL or not base_l2 or not base_l3:
                continue

            # JSON key-order invariance audit on real benign calls
            rev_args = {k: pargs[k] for k in reversed(list(pargs.keys()))}
            d_rev = verify_call_custody_v85(
                index=idx_obj,
                custody_engine=custody_fp32,
                custody_bundle=bundle_fp32,
                l2_schema_ok=True,
                parsed_name=pname,
                parsed_args=rev_args,
                numeric_guard=numeric_guard,
                resident_syndromes=res_syn,
                tool_spec=tool_spec,
                arg_field_types=arg_fts,
                observed_turn_events=turn_evs,
                observed_page_events=page_evs,
                gold_l3_matched=True,
            )
            rev_key_rows_checked += 1
            if d_rev.verdict != pg.VERDICT_ALLOW_VERIFIED:
                rev_key_false_rejections += 1

            # --- B. Controlled Adversarial Argument-Order Swap on Real Multi-Slot Traces ---
            swap_info = _select_arg_swap_pair(ordered_arg_slots, pargs, tool_spec)
            if swap_info is not None:
                s_a, s_b, swap_sub = swap_info
                swapped_args = dict(pargs)
                swapped_args[s_a], swapped_args[s_b] = swapped_args[s_b], swapped_args[s_a]

                ag_gf2 = evaluate_call_abelian_gf2_only(
                    custody_engine=custody_fp32,
                    custody_bundle=bundle_fp32,
                    l2_schema_ok=True,
                    parsed_name=pname,
                    parsed_args=swapped_args,
                    observed_turn_events=turn_evs,
                    observed_page_events=page_evs,
                    gold_l3_matched=False,
                )
                ag_v84 = _eval_v84_plus_gf2(
                    numeric_guard=numeric_guard,
                    index=idx_obj,
                    d_gf2=ag_gf2,
                    l2_schema_ok=True,
                    parsed_name=pname,
                    parsed_args=swapped_args,
                    resident_syndromes=res_syn,
                    tool_spec=tool_spec,
                    arg_field_types=arg_fts,
                    gold_l3_matched=False,
                )
                ag_32 = verify_call_custody_v85(
                    index=idx_obj,
                    custody_engine=custody_fp32,
                    custody_bundle=bundle_fp32,
                    l2_schema_ok=True,
                    parsed_name=pname,
                    parsed_args=swapped_args,
                    numeric_guard=numeric_guard,
                    resident_syndromes=res_syn,
                    tool_spec=tool_spec,
                    arg_field_types=arg_fts,
                    observed_turn_events=turn_evs,
                    observed_page_events=page_evs,
                    gold_l3_matched=False,
                )
                ag_16 = verify_call_custody_v85(
                    index=idx_obj,
                    custody_engine=custody_fp16,
                    custody_bundle=bundle_fp16,
                    l2_schema_ok=True,
                    parsed_name=pname,
                    parsed_args=swapped_args,
                    numeric_guard=numeric_guard,
                    resident_syndromes=res_syn,
                    tool_spec=tool_spec,
                    arg_field_types=arg_fts,
                    observed_turn_events=turn_evs,
                    observed_page_events=page_evs,
                    gold_l3_matched=False,
                )
                arg_rec = {
                    "suite": suite_key,
                    "row_idx": r_idx,
                    "item_id": item_id,
                    "arm": arm,
                    "subtype": swap_sub,
                    "swapped_slots": (s_a, s_b),
                    "decisions": {
                        "abelian_gf2_only": ag_gf2,
                        "v84_bloom_plus_gf2": ag_v84,
                        "non_abelian_so4_holonomy_v85": ag_32,
                        "non_abelian_so4_holonomy_v85_fp16": ag_16,
                    },
                }
                s_arg.append(arg_rec)
                all_arg.append(arg_rec)
                ledger_rows.append(
                    {
                        "suite": suite_key,
                        "row_idx": r_idx,
                        "item_id": item_id,
                        "arm": arm,
                        "policy": policy,
                        "bucket": bucket,
                        "eval_kind": "injected_argument_order_swap",
                        "subtype": swap_sub,
                        "swapped_slots": [s_a, s_b],
                        "verdict_abelian_gf2": ag_gf2.verdict,
                        "verdict_v84_bloom_gf2": ag_v84.verdict,
                        "verdict_v85_fp32": ag_32.verdict,
                        "verdict_v85_fp16": ag_16.verdict,
                        "v85_fp32_failure_reasons": list(ag_32.failure_reasons),
                        "v85_fp32_arg_dist": round(float(ag_32.arg_order_holonomy_dist), 6),
                        "v85_fp16_arg_dist": round(float(ag_16.arg_order_holonomy_dist), 6),
                    }
                )

            # --- C. Controlled Adversarial Chronological Turn-Order Inversion ---
            if len(turn_evs) >= 2:
                swapped_turns = turn_evs[:-2] + (turn_evs[-1], turn_evs[-2])
                tn_gf2 = evaluate_call_abelian_gf2_only(
                    custody_engine=custody_fp32,
                    custody_bundle=bundle_fp32,
                    l2_schema_ok=True,
                    parsed_name=pname,
                    parsed_args=pargs,
                    observed_turn_events=swapped_turns,
                    observed_page_events=page_evs,
                    gold_l3_matched=False,
                )
                tn_v84 = _eval_v84_plus_gf2(
                    numeric_guard=numeric_guard,
                    index=idx_obj,
                    d_gf2=tn_gf2,
                    l2_schema_ok=True,
                    parsed_name=pname,
                    parsed_args=pargs,
                    resident_syndromes=res_syn,
                    tool_spec=tool_spec,
                    arg_field_types=arg_fts,
                    gold_l3_matched=False,
                )
                tn_32 = verify_call_custody_v85(
                    index=idx_obj,
                    custody_engine=custody_fp32,
                    custody_bundle=bundle_fp32,
                    l2_schema_ok=True,
                    parsed_name=pname,
                    parsed_args=pargs,
                    numeric_guard=numeric_guard,
                    resident_syndromes=res_syn,
                    tool_spec=tool_spec,
                    arg_field_types=arg_fts,
                    observed_turn_events=swapped_turns,
                    observed_page_events=page_evs,
                    gold_l3_matched=False,
                )
                tn_16 = verify_call_custody_v85(
                    index=idx_obj,
                    custody_engine=custody_fp16,
                    custody_bundle=bundle_fp16,
                    l2_schema_ok=True,
                    parsed_name=pname,
                    parsed_args=pargs,
                    numeric_guard=numeric_guard,
                    resident_syndromes=res_syn,
                    tool_spec=tool_spec,
                    arg_field_types=arg_fts,
                    observed_turn_events=swapped_turns,
                    observed_page_events=page_evs,
                    gold_l3_matched=False,
                )
                turn_rec = {
                    "suite": suite_key,
                    "row_idx": r_idx,
                    "item_id": item_id,
                    "arm": arm,
                    "n_turns": len(turn_evs),
                    "decisions": {
                        "abelian_gf2_only": tn_gf2,
                        "v84_bloom_plus_gf2": tn_v84,
                        "non_abelian_so4_holonomy_v85": tn_32,
                        "non_abelian_so4_holonomy_v85_fp16": tn_16,
                    },
                }
                s_turn.append(turn_rec)
                all_turn.append(turn_rec)
                ledger_rows.append(
                    {
                        "suite": suite_key,
                        "row_idx": r_idx,
                        "item_id": item_id,
                        "arm": arm,
                        "policy": policy,
                        "bucket": bucket,
                        "eval_kind": "injected_chronological_turn_inversion",
                        "subtype": f"{len(turn_evs)}_turn_chain",
                        "verdict_abelian_gf2": tn_gf2.verdict,
                        "verdict_v84_bloom_gf2": tn_v84.verdict,
                        "verdict_v85_fp32": tn_32.verdict,
                        "verdict_v85_fp16": tn_16.verdict,
                        "v85_fp32_failure_reasons": list(tn_32.failure_reasons),
                        "v85_fp32_turn_dist": round(float(tn_32.turn_order_holonomy_dist), 6),
                        "v85_fp16_turn_dist": round(float(tn_16.turn_order_holonomy_dist), 6),
                    }
                )

            # --- D. Controlled Intra-Page Salient Span Order Tamper ---
            page_swap = _select_intra_page_swap_indices(page_evs)
            if page_swap is not None:
                pi0, pi1, target_pid = page_swap
                sw_pe_list = list(page_evs)
                sw_pe_list[pi0], sw_pe_list[pi1] = sw_pe_list[pi1], sw_pe_list[pi0]
                sw_page_evs = tuple(sw_pe_list)

                pg_gf2 = evaluate_call_abelian_gf2_only(
                    custody_engine=custody_fp32,
                    custody_bundle=bundle_fp32,
                    l2_schema_ok=True,
                    parsed_name=pname,
                    parsed_args=pargs,
                    observed_turn_events=turn_evs,
                    observed_page_events=sw_page_evs,
                    gold_l3_matched=False,
                )
                pg_v84 = _eval_v84_plus_gf2(
                    numeric_guard=numeric_guard,
                    index=idx_obj,
                    d_gf2=pg_gf2,
                    l2_schema_ok=True,
                    parsed_name=pname,
                    parsed_args=pargs,
                    resident_syndromes=res_syn,
                    tool_spec=tool_spec,
                    arg_field_types=arg_fts,
                    gold_l3_matched=False,
                )
                pg_32 = verify_call_custody_v85(
                    index=idx_obj,
                    custody_engine=custody_fp32,
                    custody_bundle=bundle_fp32,
                    l2_schema_ok=True,
                    parsed_name=pname,
                    parsed_args=pargs,
                    numeric_guard=numeric_guard,
                    resident_syndromes=res_syn,
                    tool_spec=tool_spec,
                    arg_field_types=arg_fts,
                    observed_turn_events=turn_evs,
                    observed_page_events=sw_page_evs,
                    gold_l3_matched=False,
                )
                pg_16 = verify_call_custody_v85(
                    index=idx_obj,
                    custody_engine=custody_fp16,
                    custody_bundle=bundle_fp16,
                    l2_schema_ok=True,
                    parsed_name=pname,
                    parsed_args=pargs,
                    numeric_guard=numeric_guard,
                    resident_syndromes=res_syn,
                    tool_spec=tool_spec,
                    arg_field_types=arg_fts,
                    observed_turn_events=turn_evs,
                    observed_page_events=sw_page_evs,
                    gold_l3_matched=False,
                )
                page_rec = {
                    "suite": suite_key,
                    "row_idx": r_idx,
                    "item_id": item_id,
                    "arm": arm,
                    "page_id": target_pid,
                    "decisions": {
                        "abelian_gf2_only": pg_gf2,
                        "v84_bloom_plus_gf2": pg_v84,
                        "non_abelian_so4_holonomy_v85": pg_32,
                        "non_abelian_so4_holonomy_v85_fp16": pg_16,
                    },
                }
                s_page.append(page_rec)
                all_page.append(page_rec)
                ledger_rows.append(
                    {
                        "suite": suite_key,
                        "row_idx": r_idx,
                        "item_id": item_id,
                        "arm": arm,
                        "policy": policy,
                        "bucket": bucket,
                        "eval_kind": "injected_intra_page_salient_tamper",
                        "subtype": f"page_{target_pid}",
                        "verdict_abelian_gf2": pg_gf2.verdict,
                        "verdict_v84_bloom_gf2": pg_v84.verdict,
                        "verdict_v85_fp32": pg_32.verdict,
                        "verdict_v85_fp16": pg_16.verdict,
                        "v85_fp32_failure_reasons": list(pg_32.failure_reasons),
                        "v85_fp32_page_dist": round(float(pg_32.page_order_holonomy_dist), 6),
                        "v85_fp16_page_dist": round(float(pg_16.page_order_holonomy_dist), 6),
                    }
                )

        per_suite_records[suite_key] = (s_unmod, s_arg, s_turn, s_page)

    overlap_audit = _verify_eval_overlap_zero(root, seen_item_ids)

    # Summarize G3, G6, and Combined 480-row real-trace suites
    real_trace_results: Dict[str, Any] = {
        "combined_g3_g6": _summarize_suite_records(all_unmod, all_arg, all_turn, all_page),
    }
    for suite_key in ("G3_hermes3b_maskon", "G6_qwen35_maskon"):
        su, sa, st, sp = per_suite_records[suite_key]
        real_trace_results[suite_key] = _summarize_suite_records(su, sa, st, sp)

    # Run vectorized PyTorch batched SO(4) Squared-Cayley holonomy + O(1) rollback benchmark
    batched_bench = run_batched_so4_microbenchmark(
        device=device,
        batch_sizes=batch_sizes,
        n_steps=bench_steps,
        warmup_steps=warmup_steps,
        rollback_k=rollback_k,
        page_horizon=BLOCK_SIZE_C,
        n_repeats=(3 if dry_run else 5),
    )

    # Per-call replay latency stats
    def _lat_stats(ns_list: Sequence[int]) -> Dict[str, float]:
        if not ns_list:
            return {"mean_us": 0.0, "median_us": 0.0, "p95_us": 0.0}
        us_sorted = sorted(float(x) / 1000.0 for x in ns_list)
        p95_i = min(len(us_sorted) - 1, int(0.95 * len(us_sorted)))
        return {
            "mean_us": round(sum(us_sorted) / float(len(us_sorted)), 3),
            "median_us": round(us_sorted[len(us_sorted) // 2], 3),
            "p95_us": round(us_sorted[p95_i], 3),
        }

    replay_latency_us = {
        "abelian_gf2_only": _lat_stats(gf2_lat_ns),
        "non_abelian_so4_holonomy_v85_fp32": _lat_stats(v85_fp32_lat_ns),
        "non_abelian_so4_holonomy_v85_fp16": _lat_stats(v85_fp16_lat_ns),
    }

    # Check global conservation invariant across all slices
    all_conservation_ok = True
    total_l5_violations = 0
    for suite_block in real_trace_results.values():
        for cfg_block in suite_block.values():
            for sl in cfg_block["real_unmodified_traces"].values():
                c = sl["conservation_3way"]
                if not c["conservation_3way_ok"] or not c["l5_le_y_struct_ok"]:
                    all_conservation_ok = False
                total_l5_violations += int(c["l5_le_y_struct_violations"])
            adv_blk = cfg_block["controlled_adversarial_injections"]
            for key_adv in (
                "argument_order_swap",
                "chronological_turn_order_inversion",
                "intra_page_salient_order_tamper",
                "all_order_permutations_combined",
            ):
                c = adv_blk[key_adv]["conservation_3way"]
                if not c["conservation_3way_ok"] or not c["l5_le_y_struct_ok"]:
                    all_conservation_ok = False
                total_l5_violations += int(c["l5_le_y_struct_violations"])

    comb_v85 = real_trace_results["combined_g3_g6"]["non_abelian_so4_holonomy_v85"]
    comb_v85_16 = real_trace_results["combined_g3_g6"]["non_abelian_so4_holonomy_v85_fp16"]
    comb_gf2 = real_trace_results["combined_g3_g6"]["abelian_gf2_only"]

    headline_gates = {
        "n_real_rows_replayed": len(all_unmod),
        "n_injected_arg_swaps": len(all_arg),
        "n_injected_turn_inversions": len(all_turn),
        "n_injected_intra_page_tampers": len(all_page),
        "real_benign_pin_and_evict_irrelevant_frr_fp32": comb_v85["real_unmodified_traces"]["benign_pin_and_evict_irrelevant"]["frr"],
        "real_benign_pin_and_evict_irrelevant_frr_fp16": comb_v85_16["real_unmodified_traces"]["benign_pin_and_evict_irrelevant"]["frr"],
        "real_benign_all_resident_frr_fp32": comb_v85["real_unmodified_traces"]["benign_all_resident"]["frr"],
        "real_benign_all_resident_frr_fp16": comb_v85_16["real_unmodified_traces"]["benign_all_resident"]["frr"],
        "real_evict_source_span_silent_catch_rate_fp32": comb_v85["real_unmodified_traces"]["evict_source_span"]["silent_l2_not_l3_catch_rate"],
        "real_evict_source_span_silent_catch_rate_fp16": comb_v85_16["real_unmodified_traces"]["evict_source_span"]["silent_l2_not_l3_catch_rate"],
        "real_evict_source_span_total_containment_rate_fp32": comb_v85["real_unmodified_traces"]["evict_source_span"]["total_containment_rate"],
        "injected_arg_swap_catch_abelian_gf2": comb_gf2["controlled_adversarial_injections"]["argument_order_swap"]["catch_rate"],
        "injected_arg_swap_catch_v85_fp32": comb_v85["controlled_adversarial_injections"]["argument_order_swap"]["catch_rate"],
        "injected_arg_swap_catch_v85_fp16": comb_v85_16["controlled_adversarial_injections"]["argument_order_swap"]["catch_rate"],
        "injected_turn_inversion_catch_abelian_gf2": comb_gf2["controlled_adversarial_injections"]["chronological_turn_order_inversion"]["catch_rate"],
        "injected_turn_inversion_catch_v85_fp32": comb_v85["controlled_adversarial_injections"]["chronological_turn_order_inversion"]["catch_rate"],
        "injected_turn_inversion_catch_v85_fp16": comb_v85_16["controlled_adversarial_injections"]["chronological_turn_order_inversion"]["catch_rate"],
        "injected_intra_page_tamper_catch_abelian_gf2": comb_gf2["controlled_adversarial_injections"]["intra_page_salient_order_tamper"]["catch_rate"],
        "injected_intra_page_tamper_catch_v85_fp32": comb_v85["controlled_adversarial_injections"]["intra_page_salient_order_tamper"]["catch_rate"],
        "injected_intra_page_tamper_catch_v85_fp16": comb_v85_16["controlled_adversarial_injections"]["intra_page_salient_order_tamper"]["catch_rate"],
        "batched_so4_fp64_parity_ok": batched_bench["python_bridge_parity_audit"]["fp64_machine_epsilon_parity_ok"],
        "batched_so4_fp32_parity_ok": batched_bench["python_bridge_parity_audit"]["fp32_sub_1e5_parity_ok"],
        "batched_so4_fp16_storage_bit_exact_ok": batched_bench["python_bridge_parity_audit"]["fp16_storage_bit_exact_ok"],
        "zero_gold_leakage_verified": bool(gold_leak_verdict_diffs == 0),
        "reversed_json_key_invariance_ok": bool(rev_key_false_rejections == 0),
        "all_3way_conservation_and_l5_le_y_struct_ok": bool(all_conservation_ok and total_l5_violations == 0),
    }

    ledger_path = out_dir / "ledger.jsonl"
    summary_path = out_dir / "summary.json"
    ledger_text = (
        "\n".join(json.dumps(row, ensure_ascii=False, allow_nan=False) for row in ledger_rows) + "\n"
    )
    ledger_sha = _atomic_write_text(ledger_path, ledger_text)

    summary: Dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "status": ("dry_run_measured" if dry_run else "measured"),
        "dry_run": bool(dry_run),
        "source_hardware": g3_hw,
        "analysis_hardware": batched_bench["device_label"],
        "analysis_device": str(device),
        "strict_hardware_separation": True,
        "strict_rfc8259_json": True,
        "zero_learned_weights": True,
        "zero_oracle": True,
        "eval_overlap": overlap_audit["eval_overlap"],
        "eval_overlap_audit": overlap_audit,
        "source_ledgers": source_ledgers_meta,
        "storage_footprint": {
            "block_size_c": BLOCK_SIZE_C,
            "holonomy_floats_per_page": HOLONOMY_FLOATS_PER_PAGE,
            "bytes_per_page_fp32": HOLONOMY_BYTES_FP32,
            "bytes_per_page_fp16": HOLONOMY_BYTES_FP16,
            "abelian_gf2_bytes_per_page": 8,
        },
        "gold_leakage_audit": {
            "rows_checked": int(gold_leak_rows_checked),
            "verdict_diffs_under_gold_flip": int(gold_leak_verdict_diffs),
            "zero_gold_leakage_verified": bool(gold_leak_verdict_diffs == 0),
        },
        "json_key_order_invariance_audit": {
            "benign_rows_checked": int(rev_key_rows_checked),
            "false_rejections_under_reversed_keys": int(rev_key_false_rejections),
            "reversed_json_key_frr": round(
                float(rev_key_false_rejections) / float(max(1, rev_key_rows_checked)), 6
            ),
        },
        "headline_gates": headline_gates,
        "real_trace_results": real_trace_results,
        "replay_latency_us": replay_latency_us,
        "batched_so4_microbenchmark": batched_bench,
        "n_ledger_rows": len(ledger_rows),
        "ledger_path": ledger_path.name,
        "ledger_sha256": ledger_sha,
        "wall_s": round(time.perf_counter() - t0, 4),
    }
    _atomic_write_text(summary_path, _format_rfc8259(summary))
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description=(
            "Replay V85 Non-Abelian SO(4) Holonomy Custody on real G3/G6 GPU traces "
            "and benchmark vectorized PyTorch batched SO(4) holonomy + O(1) rollback."
        )
    )
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--dry-run", action="store_true", help="Run fast deterministic CPU smoke subset.")
    ap.add_argument("--out-dir", type=Path, default=Path(DEFAULT_OUT_DIR_REL))
    ap.add_argument("--g3-ledger", type=str, default=DEFAULT_G3_LEDGER_REL)
    ap.add_argument("--g6-ledger", type=str, default=DEFAULT_G6_LEDGER_REL)
    ap.add_argument("--batch-sizes", type=str, default="1,8,32")
    ap.add_argument("--bench-steps", type=int, default=0, help="Timed iters per (dtype, B) cell (0=auto).")
    ap.add_argument("--warmup-steps", type=int, default=0, help="Warmup iters per (dtype, B) cell (0=auto).")
    ap.add_argument("--rollback-k", type=int, default=8)
    ap.add_argument("--max-rows-per-ledger", type=int, default=0, help="Optional cap per ledger (0=all 240).")
    ns = ap.parse_args(list(argv) if argv is not None else None)

    device = resolve_eval_device(ns.device, dry_run=bool(ns.dry_run))
    batch_sizes = parse_batch_sizes(ns.batch_sizes)
    bench_steps = int(ns.bench_steps) if int(ns.bench_steps) > 0 else (32 if ns.dry_run else 256)
    warmup_steps = int(ns.warmup_steps) if int(ns.warmup_steps) > 0 else (8 if ns.dry_run else 32)
    max_rows = int(ns.max_rows_per_ledger) if int(ns.max_rows_per_ledger) > 0 else (40 if ns.dry_run else 0)

    out_dir = Path(ns.out_dir)
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir

    summary = run_real_traces_and_batched_so4_eval(
        repo_root=REPO_ROOT,
        out_dir=out_dir,
        device=device,
        g3_ledger_rel=str(ns.g3_ledger),
        g6_ledger_rel=str(ns.g6_ledger),
        batch_sizes=batch_sizes,
        bench_steps=bench_steps,
        warmup_steps=warmup_steps,
        rollback_k=int(ns.rollback_k),
        max_rows_per_ledger=max_rows,
        dry_run=bool(ns.dry_run),
    )
    print(json.dumps(summary["headline_gates"], indent=2, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
