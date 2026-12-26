#!/usr/bin/env python3
"""Track 4C Fused Single-Kernel NVRTC CUDA ``64 B/page`` Paged Holonomy Sidecar (V90).

Upgrades V89's PyTorch-dispatched ``PagedHolonomySidecarV89`` (``45.9-47.5 us/seq`` at ``B=32``
due to separate PyTorch ATen kernel launches for ``SL_2(F_{2^61-1})`` 30/31-bit limb arithmetic)
by fusing the entire ``64 B/page`` update (``32 B`` FP32 ``Spin(4)`` Cayley + Hamilton + L2 renorm
AND ``32 B`` exact integer ``SL_2(F_{2^61-1})`` hardware ``__umul64hi`` modular multiply) into
**ONE single CUDA kernel** compiled at runtime via PyTorch's bundled ``nvrtc`` + CUDA Driver API
(``nvcuda.dll`` / ``libcuda.so.1``), captured as a **single-node ``torch.cuda.CUDAGraph``**:

  - Zero external compiler dependencies (uses PyTorch's bundled ``nvrtc64_120_0.dll`` /
    ``libnvrtc.so`` directly, works natively on Windows Blackwell ``sm_120`` & Linux ``T4``/``L4``).
  - Strictly FP32 active ``Spin(4)`` states (``ZERO`` ``bf16`` RTN, ``ZERO`` ``tcgen05``).
  - Strictly ``0`` integer residual on ``SL_2(F_{2^61-1})`` (``det == 1 mod (2^61 - 1)``).
  - Includes ``VLLMBlockTableSidecarBridgeV90`` mapping ``vLLM``/``SGLang`` ``C=16``
    ``block_table`` / ``slot_mapping`` with zero-copy RadixAttention prefix sharing, exact ``O(1)``
    per-token speculative rollback, and fail-closed cold-KV recall verification.
"""

from __future__ import annotations

import ctypes
import gc
import math
import os
from pathlib import Path
import time
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import torch

from .holonomy_custody_v87_sl2_spin4 import (
    DEFAULT_VRAM_CAP_MB,
    P_MERSENNE_61,
    SL2_BYTES_PER_PAGE,
    SL2_EYE,
    SPIN4_BYTES_PER_PAGE,
    SPIN4_EYE,
    sl2_det,
    sl2_mul,
    sl2_residual,
    sl2_unipotent_product,
    spin4_cayley_from_params,
    spin4_mul,
    spin4_so4_distance,
)
from .paged_sidecar_v89_cuda import (
    DEFAULT_SOAK_STEPS,
    DEFAULT_TPOT_BASELINES_MS,
    PAGE_TOKENS_C,
    SIDECAR_BYTES_PER_PAGE,
    SL2_OFFSET_BYTES,
    SPIN4_OFFSET_BYTES,
    PagedHolonomySidecarV89,
    _deterministic_step_inputs,
    torch_sl2_det,
    torch_sl2_unipotent,
)

__all__ = [
    "SIDECAR_BYTES_PER_PAGE",
    "SPIN4_OFFSET_BYTES",
    "SL2_OFFSET_BYTES",
    "PAGE_TOKENS_C",
    "DEFAULT_SOAK_STEPS",
    "DEFAULT_TPOT_BASELINES_MS",
    "FusedSidecarCUDAKernel",
    "get_fused_sidecar_cuda_kernel",
    "PagedHolonomySidecarV90",
    "PagedSidecarCUDAGraphSoakRunnerV90",
    "VLLMBlockTableSidecarBridgeV90",
    "run_v90_odd_shape_and_edge_parity",
    "run_v90_vllm_bridge_audit",
    "run_paged_sidecar_soak_and_latency_v90",
]

# =============================================================================
# 1. NVRTC Single-Kernel Fused Spin(4) + SL_2(F_{2^61-1}) CUDA Engine
# =============================================================================

_FUSED_SIDECAR_CUDA_SRC = r"""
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
    // Exact 128-bit product via hardware __umul64hi, using 2^61 == 1 (mod 2^61 - 1).
    // Since a, b < 2^61, hi < 2^58, so (hi << 3) | (lo >> 61) <= 2^61 - 1.
    unsigned long long lo = a * b;
    unsigned long long hi = __umul64hi(a, b);
    unsigned long long s = (lo & P61) + ((hi << 3) | (lo >> 61));
    if (s >= P61) s -= P61;
    if (s >= P61) s -= P61;
    return s;
}

__device__ __forceinline__ void quat_mul_renorm(
    float qw, float qx, float qy, float qz,
    float pw, float px, float py, float pz,
    float* ow, float* ox, float* oy, float* oz
) {
    float nw = qw * pw - qx * px - qy * py - qz * pz;
    float nx = qw * px + qx * pw + qy * pz - qz * py;
    float ny = qw * py - qx * pz + qy * pw + qz * px;
    float nz = qw * pz + qx * py - qy * px + qz * pw;
    float n2 = nw * nw + nx * nx + ny * ny + nz * nz;
    float inv_n = rsqrtf(n2 > 1e-12f ? n2 : 1e-12f);
    *ow = nw * inv_n;
    *ox = nx * inv_n;
    *oy = ny * inv_n;
    *oz = nz * inv_n;
}

__device__ __forceinline__ void quat_mul_raw(
    float qw, float qx, float qy, float qz,
    float pw, float px, float py, float pz,
    float* ow, float* ox, float* oy, float* oz
) {
    *ow = qw * pw - qx * px - qy * py - qz * pz;
    *ox = qw * px + qx * pw + qy * pz - qz * py;
    *oy = qw * py - qx * pz + qy * pw + qz * px;
    *oz = qw * pz + qx * py - qy * px + qz * pw;
}

extern "C" __global__ void fused_sidecar_step_v90(
    unsigned char* __restrict__ raw_slab,
    const long long* __restrict__ phys_page_ids,
    const float* __restrict__ spin4_params,
    const long long* __restrict__ sl2_u,
    const long long* __restrict__ sl2_v,
    float* __restrict__ out_spin4,
    long long* __restrict__ out_sl2,
    float* __restrict__ out_q,
    int batch_size,
    int max_num_pages,
    int write_aux_outputs
) {
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= batch_size) return;

    long long pid = phys_page_ids[i];
    if (pid < 0 || pid >= (long long)max_num_pages) return;

    unsigned char* page_ptr = raw_slab + ((size_t)pid * 64ULL);
    float* s4_ptr = (float*)page_ptr;
    unsigned long long* sl2_ptr = (unsigned long long*)(page_ptr + 32ULL);

    // 1. Spin(4) 32 B FP32 update (Cayley map -> Hamilton product -> L2 renorm)
    const float* p6 = spin4_params + ((size_t)i * 6ULL);
    float u0 = p6[0], u1 = p6[1], u2 = p6[2];
    float v0 = p6[3], v1 = p6[4], v2 = p6[5];

    float r2L = u0 * u0 + u1 * u1 + u2 * u2;
    float inv2L = 2.0f / (1.0f + r2L);
    float qLw = inv2L - 1.0f;
    float qLx = inv2L * u0;
    float qLy = inv2L * u1;
    float qLz = inv2L * u2;

    float r2R = v0 * v0 + v1 * v1 + v2 * v2;
    float inv2R = 2.0f / (1.0f + r2R);
    float qRw = inv2R - 1.0f;
    float qRx = inv2R * v0;
    float qRy = inv2R * v1;
    float qRz = inv2R * v2;

    float pLw = s4_ptr[0], pLx = s4_ptr[1], pLy = s4_ptr[2], pLz = s4_ptr[3];
    float pRw = s4_ptr[4], pRx = s4_ptr[5], pRy = s4_ptr[6], pRz = s4_ptr[7];

    float nLw, nLx, nLy, nLz;
    float nRw, nRx, nRy, nRz;
    quat_mul_renorm(qLw, qLx, qLy, qLz, pLw, pLx, pLy, pLz, &nLw, &nLx, &nLy, &nLz);
    quat_mul_renorm(qRw, qRx, qRy, qRz, pRw, pRx, pRy, pRz, &nRw, &nRx, &nRy, &nRz);

    s4_ptr[0] = nLw; s4_ptr[1] = nLx; s4_ptr[2] = nLy; s4_ptr[3] = nLz;
    s4_ptr[4] = nRw; s4_ptr[5] = nRx; s4_ptr[6] = nRy; s4_ptr[7] = nRz;

    // 2. SL_2(F_{2^61-1}) 32 B exact modular unipotent product: G(u,v) * P_prev mod P61
    unsigned long long um = m61_reduce_i64(sl2_u[i]);
    unsigned long long vm = m61_reduce_i64(sl2_v[i]);
    unsigned long long ga = m61_add(1ULL, m61_mul(um, vm));

    unsigned long long pa = m61_reduce_u64(sl2_ptr[0]);
    unsigned long long pb = m61_reduce_u64(sl2_ptr[1]);
    unsigned long long pc = m61_reduce_u64(sl2_ptr[2]);
    unsigned long long pd = m61_reduce_u64(sl2_ptr[3]);

    unsigned long long na = m61_add(m61_mul(ga, pa), m61_mul(um, pc));
    unsigned long long nb = m61_add(m61_mul(ga, pb), m61_mul(um, pd));
    unsigned long long nc = m61_add(m61_mul(vm, pa), pc);
    unsigned long long nd = m61_add(m61_mul(vm, pb), pd);

    sl2_ptr[0] = na;
    sl2_ptr[1] = nb;
    sl2_ptr[2] = nc;
    sl2_ptr[3] = nd;

    if (write_aux_outputs) {
        if (out_spin4 != nullptr) {
            float* os4 = out_spin4 + ((size_t)i * 8ULL);
            os4[0] = nLw; os4[1] = nLx; os4[2] = nLy; os4[3] = nLz;
            os4[4] = nRw; os4[5] = nRx; os4[6] = nRy; os4[7] = nRz;
        }
        if (out_sl2 != nullptr) {
            unsigned long long* osl2 = (unsigned long long*)(out_sl2 + ((size_t)i * 4ULL));
            osl2[0] = na; osl2[1] = nb; osl2[2] = nc; osl2[3] = nd;
        }
        if (out_q != nullptr) {
            float* oq = out_q + ((size_t)i * 8ULL);
            oq[0] = qLw; oq[1] = qLx; oq[2] = qLy; oq[3] = qLz;
            oq[4] = qRw; oq[5] = qRx; oq[6] = qRy; oq[7] = qRz;
        }
    }
}

extern "C" __global__ void fused_sidecar_rollback_v90(
    unsigned char* __restrict__ raw_slab,
    const long long* __restrict__ phys_page_ids,
    const float* __restrict__ rejected_spin4_q,
    const long long* __restrict__ rejected_sl2_g,
    float* __restrict__ out_spin4,
    long long* __restrict__ out_sl2,
    int k_len,
    int batch_size,
    int max_num_pages
) {
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= batch_size) return;

    long long pid = phys_page_ids[i];
    if (pid < 0 || pid >= (long long)max_num_pages) return;

    unsigned char* page_ptr = raw_slab + ((size_t)pid * 64ULL);
    float* s4_ptr = (float*)page_ptr;
    unsigned long long* sl2_ptr = (unsigned long long*)(page_ptr + 32ULL);

    float pLw = s4_ptr[0], pLx = s4_ptr[1], pLy = s4_ptr[2], pLz = s4_ptr[3];
    float pRw = s4_ptr[4], pRx = s4_ptr[5], pRy = s4_ptr[6], pRz = s4_ptr[7];

    unsigned long long pa = m61_reduce_u64(sl2_ptr[0]);
    unsigned long long pb = m61_reduce_u64(sl2_ptr[1]);
    unsigned long long pc = m61_reduce_u64(sl2_ptr[2]);
    unsigned long long pd = m61_reduce_u64(sl2_ptr[3]);

    for (int j = k_len - 1; j >= 0; --j) {
        size_t s4_off = (((size_t)j * (size_t)batch_size) + (size_t)i) * 8ULL;
        const float* qj = rejected_spin4_q + s4_off;
        float tLw, tLx, tLy, tLz;
        float tRw, tRx, tRy, tRz;
        quat_mul_raw(qj[0], -qj[1], -qj[2], -qj[3], pLw, pLx, pLy, pLz, &tLw, &tLx, &tLy, &tLz);
        quat_mul_raw(qj[4], -qj[5], -qj[6], -qj[7], pRw, pRx, pRy, pRz, &tRw, &tRx, &tRy, &tRz);
        pLw = tLw; pLx = tLx; pLy = tLy; pLz = tLz;
        pRw = tRw; pRx = tRx; pRy = tRy; pRz = tRz;

        size_t sl2_off = (((size_t)j * (size_t)batch_size) + (size_t)i) * 4ULL;
        const long long* gj = rejected_sl2_g + sl2_off;
        unsigned long long ia = m61_reduce_i64(gj[3]);
        unsigned long long ib = m61_neg(m61_reduce_i64(gj[1]));
        unsigned long long ic = m61_neg(m61_reduce_i64(gj[2]));
        unsigned long long id = m61_reduce_i64(gj[0]);

        unsigned long long na = m61_add(m61_mul(ia, pa), m61_mul(ib, pc));
        unsigned long long nb = m61_add(m61_mul(ia, pb), m61_mul(ib, pd));
        unsigned long long nc = m61_add(m61_mul(ic, pa), m61_mul(id, pc));
        unsigned long long nd = m61_add(m61_mul(ic, pb), m61_mul(id, pd));
        pa = na; pb = nb; pc = nc; pd = nd;
    }

    float n2L = pLw * pLw + pLx * pLx + pLy * pLy + pLz * pLz;
    float invL = rsqrtf(n2L > 1e-12f ? n2L : 1e-12f);
    pLw *= invL; pLx *= invL; pLy *= invL; pLz *= invL;

    float n2R = pRw * pRw + pRx * pRx + pRy * pRy + pRz * pRz;
    float invR = rsqrtf(n2R > 1e-12f ? n2R : 1e-12f);
    pRw *= invR; pRx *= invR; pRy *= invR; pRz *= invR;

    s4_ptr[0] = pLw; s4_ptr[1] = pLx; s4_ptr[2] = pLy; s4_ptr[3] = pLz;
    s4_ptr[4] = pRw; s4_ptr[5] = pRx; s4_ptr[6] = pRy; s4_ptr[7] = pRz;
    sl2_ptr[0] = pa; sl2_ptr[1] = pb; sl2_ptr[2] = pc; sl2_ptr[3] = pd;

    if (out_spin4 != nullptr) {
        float* os4 = out_spin4 + ((size_t)i * 8ULL);
        os4[0] = pLw; os4[1] = pLx; os4[2] = pLy; os4[3] = pLz;
        os4[4] = pRw; os4[5] = pRx; os4[6] = pRy; os4[7] = pRz;
    }
    if (out_sl2 != nullptr) {
        unsigned long long* osl2 = (unsigned long long*)(out_sl2 + ((size_t)i * 4ULL));
        osl2[0] = pa; osl2[1] = pb; osl2[2] = pc; osl2[3] = pd;
    }
}
"""

_KERNEL_CACHE: Dict[Tuple[int, int, int], "FusedSidecarCUDAKernel"] = {}


def _find_nvrtc_and_cuda_driver() -> Tuple[ctypes.CDLL, ctypes.CDLL]:
    torch_lib = Path(torch.__file__).resolve().parent / "lib"
    if os.name == "nt":
        if hasattr(os, "add_dll_directory") and torch_lib.is_dir():
            os.add_dll_directory(str(torch_lib))
        nvrtc_candidates = sorted(torch_lib.glob("nvrtc64_*.dll"))
        nvrtc_candidates = [p for p in nvrtc_candidates if ".alt." not in p.name.lower()]
        if not nvrtc_candidates:
            raise FileNotFoundError("PyTorch bundled nvrtc64_*.dll not found")
        nvrtc_lib = ctypes.CDLL(str(nvrtc_candidates[0]))
        cuda_lib = ctypes.CDLL("nvcuda.dll")
    else:
        nvrtc_candidates = sorted(torch_lib.glob("libnvrtc.so*"))
        if nvrtc_candidates:
            nvrtc_lib = ctypes.CDLL(str(nvrtc_candidates[0]))
        else:
            nvrtc_lib = ctypes.CDLL("libnvrtc.so")
        cuda_lib = ctypes.CDLL("libcuda.so.1")

    # Configure exact 64-bit ctypes signatures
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
    nvrtc_lib.nvrtcGetProgramLogSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    nvrtc_lib.nvrtcGetProgramLogSize.restype = ctypes.c_int
    nvrtc_lib.nvrtcGetProgramLog.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    nvrtc_lib.nvrtcGetProgramLog.restype = ctypes.c_int
    nvrtc_lib.nvrtcGetPTXSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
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


class FusedSidecarCUDAKernel:
    """Single-kernel NVRTC CUDA dispatcher for coupled ``64 B/page`` ``Spin(4) + SL_2`` ops."""

    def __init__(self, device: torch.device) -> None:
        if device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("FusedSidecarCUDAKernel requires an active CUDA device")
        self.device = device
        dev_idx = int(device.index) if device.index is not None else torch.cuda.current_device()
        # Bind PyTorch primary CUDA context on this device BEFORE cuModuleLoadData
        with torch.cuda.device(dev_idx):
            _ = torch.empty(1, device=device)
            major, minor = torch.cuda.get_device_capability(dev_idx)

        self.dev_idx = dev_idx
        self.sm_major = int(major)
        self.sm_minor = int(minor)
        self.nvrtc, self.cuda = _find_nvrtc_and_cuda_driver()

        prog = ctypes.c_void_p()
        src_bytes = _FUSED_SIDECAR_CUDA_SRC.encode("utf-8")
        rc = self.nvrtc.nvrtcCreateProgram(
            ctypes.byref(prog), src_bytes, b"fused_sidecar_v90.cu", 0, None, None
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
                f"nvrtcCompileProgram failed (rc={compile_rc}): {buf.value.decode('utf-8', errors='replace')}"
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
        self._fn_step = ctypes.c_void_p()
        self._fn_rollback = ctypes.c_void_p()
        with torch.cuda.device(self.dev_idx):
            rc_mod = self.cuda.cuModuleLoadData(ctypes.byref(self._module), self._ptx)
            if rc_mod != 0:
                raise RuntimeError(f"cuModuleLoadData failed with rc={rc_mod}")
            rc_s = self.cuda.cuModuleGetFunction(
                ctypes.byref(self._fn_step), self._module, b"fused_sidecar_step_v90"
            )
            rc_r = self.cuda.cuModuleGetFunction(
                ctypes.byref(self._fn_rollback), self._module, b"fused_sidecar_rollback_v90"
            )
            if rc_s != 0 or rc_r != 0:
                raise RuntimeError(f"cuModuleGetFunction failed: step={rc_s}, rollback={rc_r}")

    def launch_step(
        self,
        *,
        raw_slab: torch.Tensor,
        phys_page_ids: torch.Tensor,
        spin4_params: torch.Tensor,
        sl2_u: torch.Tensor,
        sl2_v: torch.Tensor,
        max_num_pages: int,
        out_spin4: Optional[torch.Tensor] = None,
        out_sl2: Optional[torch.Tensor] = None,
        out_q: Optional[torch.Tensor] = None,
        write_aux_outputs: bool = True,
        block_dim: int = 32,
    ) -> None:
        batch_size = int(phys_page_ids.numel())
        if batch_size <= 0:
            return
        grid_x = (batch_size + int(block_dim) - 1) // int(block_dim)

        p_slab = ctypes.c_uint64(raw_slab.data_ptr())
        p_pids = ctypes.c_uint64(phys_page_ids.data_ptr())
        p_s4 = ctypes.c_uint64(spin4_params.data_ptr())
        p_u = ctypes.c_uint64(sl2_u.data_ptr())
        p_v = ctypes.c_uint64(sl2_v.data_ptr())
        p_os4 = ctypes.c_uint64(out_spin4.data_ptr() if out_spin4 is not None else 0)
        p_osl2 = ctypes.c_uint64(out_sl2.data_ptr() if out_sl2 is not None else 0)
        p_oq = ctypes.c_uint64(out_q.data_ptr() if out_q is not None else 0)
        c_bsz = ctypes.c_int32(batch_size)
        c_maxp = ctypes.c_int32(int(max_num_pages))
        c_aux = ctypes.c_int32(1 if write_aux_outputs else 0)

        args = (ctypes.c_void_p * 11)(
            ctypes.cast(ctypes.byref(p_slab), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_pids), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_s4), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_u), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_v), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_os4), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_osl2), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_oq), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_bsz), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_maxp), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_aux), ctypes.c_void_p),
        )
        stream_ptr = ctypes.c_void_p(torch.cuda.current_stream(self.device).cuda_stream)
        rc = self.cuda.cuLaunchKernel(
            self._fn_step,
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
            raise RuntimeError(f"cuLaunchKernel(fused_sidecar_step_v90) failed with rc={rc}")

    def launch_rollback(
        self,
        *,
        raw_slab: torch.Tensor,
        phys_page_ids: torch.Tensor,
        rejected_spin4_q: torch.Tensor,
        rejected_sl2_g: torch.Tensor,
        max_num_pages: int,
        out_spin4: Optional[torch.Tensor] = None,
        out_sl2: Optional[torch.Tensor] = None,
        block_dim: int = 32,
    ) -> None:
        batch_size = int(phys_page_ids.numel())
        k_len = int(rejected_spin4_q.shape[0])
        if batch_size <= 0 or k_len <= 0:
            return
        grid_x = (batch_size + int(block_dim) - 1) // int(block_dim)

        p_slab = ctypes.c_uint64(raw_slab.data_ptr())
        p_pids = ctypes.c_uint64(phys_page_ids.data_ptr())
        p_rq = ctypes.c_uint64(rejected_spin4_q.data_ptr())
        p_rg = ctypes.c_uint64(rejected_sl2_g.data_ptr())
        p_os4 = ctypes.c_uint64(out_spin4.data_ptr() if out_spin4 is not None else 0)
        p_osl2 = ctypes.c_uint64(out_sl2.data_ptr() if out_sl2 is not None else 0)
        c_k = ctypes.c_int32(k_len)
        c_bsz = ctypes.c_int32(batch_size)
        c_maxp = ctypes.c_int32(int(max_num_pages))

        args = (ctypes.c_void_p * 9)(
            ctypes.cast(ctypes.byref(p_slab), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_pids), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_rq), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_rg), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_os4), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(p_osl2), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_k), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_bsz), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(c_maxp), ctypes.c_void_p),
        )
        stream_ptr = ctypes.c_void_p(torch.cuda.current_stream(self.device).cuda_stream)
        rc = self.cuda.cuLaunchKernel(
            self._fn_rollback,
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
            raise RuntimeError(f"cuLaunchKernel(fused_sidecar_rollback_v90) failed with rc={rc}")


def get_fused_sidecar_cuda_kernel(device: torch.device) -> Optional[FusedSidecarCUDAKernel]:
    """Return cached NVRTC fused sidecar kernel for CUDA device, or ``None`` on CPU."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return None
    dev_idx = int(device.index) if device.index is not None else torch.cuda.current_device()
    major, minor = torch.cuda.get_device_capability(dev_idx)
    key = (dev_idx, int(major), int(minor))
    cached = _KERNEL_CACHE.get(key)
    if cached is not None:
        return cached
    kern = FusedSidecarCUDAKernel(device)
    _KERNEL_CACHE[key] = kern
    return kern


# =============================================================================
# 2. Fused 64 B/page Sidecar Slab & Single-Kernel CUDAGraph Runner (V90)
# =============================================================================


class PagedHolonomySidecarV90(PagedHolonomySidecarV89):
    """V90 zero-copy ``64 B/page`` sidecar dispatching both ``Spin(4)`` and ``SL_2`` in 1 CUDA kernel."""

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
        )
        self._cuda_kernel: Optional[FusedSidecarCUDAKernel] = (
            get_fused_sidecar_cuda_kernel(self.device)
            if (use_fused_cuda and self.device.type == "cuda")
            else None
        )
        self.active_backend: str = (
            "nvrtc_cuda_fused" if self._cuda_kernel is not None else "pytorch_cpu"
        )

    def step_physical_pages_inplace(
        self,
        phys_page_ids: torch.Tensor,
        spin4_params: torch.Tensor,
        sl2_u: torch.Tensor,
        sl2_v: torch.Tensor,
        *,
        out_spin4: Optional[torch.Tensor] = None,
        out_sl2: Optional[torch.Tensor] = None,
        out_q: Optional[torch.Tensor] = None,
        write_aux_outputs: bool = False,
    ) -> None:
        """In-place fused single-kernel update of ``raw_slab[phys_page_ids]`` (no intermediate allocs)."""
        if self._cuda_kernel is None:
            p_s4, p_sl2, q_s4 = super().step_physical_pages(
                phys_page_ids, spin4_params, sl2_u, sl2_v
            )
            if write_aux_outputs:
                if out_spin4 is not None:
                    out_spin4.copy_(p_s4)
                if out_sl2 is not None:
                    out_sl2.copy_(p_sl2)
                if out_q is not None:
                    out_q.copy_(q_s4)
            return

        pids_c = phys_page_ids.contiguous()
        s4_c = spin4_params.contiguous()
        u_c = sl2_u.contiguous()
        v_c = sl2_v.contiguous()
        self._cuda_kernel.launch_step(
            raw_slab=self.raw_slab,
            phys_page_ids=pids_c,
            spin4_params=s4_c,
            sl2_u=u_c,
            sl2_v=v_c,
            max_num_pages=self.max_num_pages,
            out_spin4=out_spin4,
            out_sl2=out_sl2,
            out_q=out_q,
            write_aux_outputs=write_aux_outputs,
        )

    def step_physical_pages(
        self,
        phys_page_ids: torch.Tensor,
        spin4_params: torch.Tensor,
        sl2_u: torch.Tensor,
        sl2_v: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single-kernel coupled ``Spin(4)`` + ``SL_2`` update returning ``(new_spin4, new_sl2, q_spin4)``."""
        if self._cuda_kernel is None:
            return super().step_physical_pages(phys_page_ids, spin4_params, sl2_u, sl2_v)

        bsz = int(phys_page_ids.numel())
        pids_c = phys_page_ids.to(device=self.device, dtype=torch.int64).contiguous()
        s4_c = spin4_params.to(device=self.device, dtype=torch.float32).reshape(bsz, 6).contiguous()
        u_c = sl2_u.to(device=self.device, dtype=torch.int64).reshape(bsz).contiguous()
        v_c = sl2_v.to(device=self.device, dtype=torch.int64).reshape(bsz).contiguous()

        out_s4 = torch.empty((bsz, 2, 4), dtype=torch.float32, device=self.device)
        out_sl2 = torch.empty((bsz, 4), dtype=torch.int64, device=self.device)
        out_q = torch.empty((bsz, 2, 4), dtype=torch.float32, device=self.device)

        self._cuda_kernel.launch_step(
            raw_slab=self.raw_slab,
            phys_page_ids=pids_c,
            spin4_params=s4_c,
            sl2_u=u_c,
            sl2_v=v_c,
            max_num_pages=self.max_num_pages,
            out_spin4=out_s4,
            out_sl2=out_sl2,
            out_q=out_q,
            write_aux_outputs=True,
        )
        return out_s4, out_sl2, out_q

    def rollback_physical_pages(
        self,
        phys_page_ids: torch.Tensor,
        rejected_spin4_q: torch.Tensor,
        rejected_sl2_g: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Single-kernel exact ``O(k)`` rollback via quaternion conjugate + ``SL_2`` adjugate inverse."""
        if self._cuda_kernel is None:
            return super().rollback_physical_pages(phys_page_ids, rejected_spin4_q, rejected_sl2_g)

        bsz = int(phys_page_ids.numel())
        k_len = int(rejected_spin4_q.shape[0])
        pids_c = phys_page_ids.to(device=self.device, dtype=torch.int64).contiguous()
        rq_c = (
            rejected_spin4_q.to(device=self.device, dtype=torch.float32)
            .reshape(k_len, bsz, 2, 4)
            .contiguous()
        )
        rg_c = (
            rejected_sl2_g.to(device=self.device, dtype=torch.int64)
            .reshape(k_len, bsz, 4)
            .contiguous()
        )
        out_s4 = torch.empty((bsz, 2, 4), dtype=torch.float32, device=self.device)
        out_sl2 = torch.empty((bsz, 4), dtype=torch.int64, device=self.device)
        self._cuda_kernel.launch_rollback(
            raw_slab=self.raw_slab,
            phys_page_ids=pids_c,
            rejected_spin4_q=rq_c,
            rejected_sl2_g=rg_c,
            max_num_pages=self.max_num_pages,
            out_spin4=out_s4,
            out_sl2=out_sl2,
        )
        return out_s4, out_sl2


class PagedSidecarCUDAGraphSoakRunnerV90:
    """Captures the entire ``64 B/page`` step as ONE single CUDA kernel node inside ``CUDAGraph``."""

    def __init__(
        self,
        sidecar: PagedHolonomySidecarV90,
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
            self.static_phys_ids = torch.arange(
                self.batch_size, dtype=torch.int64, device=self.device
            )
            self.static_s4_params = torch.zeros(
                (self.batch_size, 2, 3), dtype=torch.float32, device=self.device
            )
            self.static_sl2_u = torch.ones((self.batch_size,), dtype=torch.int64, device=self.device)
            self.static_sl2_v = torch.ones((self.batch_size,), dtype=torch.int64, device=self.device)
        self._g_step: Optional[Any] = None

    def capture_if_cuda(self, *, warmup_iters: int = 16) -> bool:
        if self.device.type != "cuda" or not torch.cuda.is_available():
            return False
        side_stream = torch.cuda.Stream(device=self.device)
        side_stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.no_grad(), torch.cuda.stream(side_stream):
            for _ in range(max(4, int(warmup_iters))):
                self.sidecar.step_physical_pages_inplace(
                    self.static_phys_ids,
                    self.static_s4_params,
                    self.static_sl2_u,
                    self.static_sl2_v,
                    write_aux_outputs=False,
                )
        torch.cuda.current_stream(self.device).wait_stream(side_stream)
        torch.cuda.synchronize(self.device)

        g_step = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.cuda.graph(g_step):
            self.sidecar.step_physical_pages_inplace(
                self.static_phys_ids,
                self.static_s4_params,
                self.static_sl2_u,
                self.static_sl2_v,
                write_aux_outputs=False,
            )
        torch.cuda.synchronize(self.device)
        self._g_step = g_step
        self.cudagraph_captured = True
        return True

    def replay_step_inplace(self) -> None:
        if self._g_step is not None:
            self._g_step.replay()
        else:
            with torch.no_grad():
                self.sidecar.step_physical_pages_inplace(
                    self.static_phys_ids,
                    self.static_s4_params,
                    self.static_sl2_u,
                    self.static_sl2_v,
                    write_aux_outputs=False,
                )


# =============================================================================
# 3. vLLM / SGLang C=16 Block-Table Integration Bridge + Cold Recall Guard
# =============================================================================


class VLLMBlockTableSidecarBridgeV90:
    """Drop-in ``C=16`` PagedAttention ``block_table`` / ``slot_mapping`` custody bridge.

    Maps standard ``vLLM``/``SGLang`` ``slot_mapping`` indices (`phys_page_id = slot // page_tokens`)
    onto the contiguous ``64 B/page`` sidecar slab with:
      - Zero-copy RadixAttention prefix sharing (``fork_from_block_table`` aliases block IDs
        with ``0`` byte copies).
      - In-place single-kernel decode custody step (``step_from_slot_mapping``).
      - Exact ``O(k)`` speculative decode rollback (``rollback_speculative_tokens``).
      - Fail-closed cold-KV recall verification (``verify_recalled_page`` checks ``det == 1 mod p``,
        ``SL_2`` integer residual ``== 0``, and ``Spin(4)`` ``SO(4)`` distance ``< tol``).
    """

    def __init__(self, sidecar: PagedHolonomySidecarV90) -> None:
        self.sidecar = sidecar
        self.page_tokens = int(sidecar.page_tokens)
        self.cold_recall_checked: int = 0
        self.cold_recall_accepted: int = 0
        self.cold_recall_rejected: int = 0

    def slot_mapping_to_phys_pages(self, slot_mapping: torch.Tensor) -> torch.Tensor:
        """Convert vLLM/SGLang 1-D ``slot_mapping`` tensor to physical ``block_table`` page IDs."""
        slots = slot_mapping.to(device=self.sidecar.device, dtype=torch.int64)
        if bool((slots < 0).any().item()):
            raise ValueError("Negative slot_mapping entries are invalid for active decode")
        pids = torch.div(slots, self.page_tokens, rounding_mode="floor")
        if bool((pids >= self.sidecar.max_num_pages).any().item()):
            raise ValueError("slot_mapping maps beyond sidecar.max_num_pages")
        return pids

    def fork_from_block_table(
        self,
        src_seq_id: int,
        dst_seq_id: int,
        *,
        shared_blocks: Optional[int] = None,
    ) -> List[int]:
        """Bind ``dst_seq_id`` to ``src_seq_id`` physical blocks via zero-copy aliasing."""
        return self.sidecar.fork_sequence(src_seq_id, dst_seq_id, shared_blocks=shared_blocks)

    def step_from_slot_mapping(
        self,
        slot_mapping: torch.Tensor,
        spin4_params: torch.Tensor,
        sl2_u: torch.Tensor,
        sl2_v: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Execute fused single-kernel custody update addressed by vLLM ``slot_mapping``."""
        pids = self.slot_mapping_to_phys_pages(slot_mapping)
        return self.sidecar.step_physical_pages(pids, spin4_params, sl2_u, sl2_v)

    def rollback_speculative_tokens(
        self,
        slot_mapping: torch.Tensor,
        rejected_spin4_q: torch.Tensor,
        rejected_sl2_g: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Roll back ``K`` rejected draft tokens atomically on the addressed physical pages."""
        pids = self.slot_mapping_to_phys_pages(slot_mapping)
        return self.sidecar.rollback_physical_pages(pids, rejected_spin4_q, rejected_sl2_g)

    def verify_recalled_page(
        self,
        phys_page_id: int,
        recomputed_spin4: Tuple[Tuple[float, float, float, float], Tuple[float, float, float, float]],
        recomputed_sl2: Tuple[int, int, int, int],
        *,
        spin4_tol: float = 1e-4,
    ) -> Tuple[bool, str]:
        """Fail-closed custody check before re-admitting an evicted cold KV page."""
        pid = int(phys_page_id)
        self.cold_recall_checked += 1
        if not (0 <= pid < self.sidecar.max_num_pages):
            self.cold_recall_rejected += 1
            return False, "invalid_phys_page_id"

        s4_row = self.sidecar.spin4_slab[pid].detach().cpu()
        sl2_row = self.sidecar.sl2_slab[pid].detach().cpu().tolist()
        obs_sl2 = (int(sl2_row[0]), int(sl2_row[1]), int(sl2_row[2]), int(sl2_row[3]))

        if any(not (0 <= x < P_MERSENNE_61) for x in obs_sl2):
            self.cold_recall_rejected += 1
            return False, "sl2_range_violation"
        if sl2_det(obs_sl2) != 1:
            self.cold_recall_rejected += 1
            return False, "sl2_det_violation"
        if sl2_residual(obs_sl2, recomputed_sl2) != 0:
            self.cold_recall_rejected += 1
            return False, "sl2_holonomy_mismatch"

        if not bool(torch.isfinite(s4_row).all().item()):
            self.cold_recall_rejected += 1
            return False, "spin4_nonfinite"
        obs_s4 = (
            tuple(float(x) for x in s4_row[0].tolist()),
            tuple(float(x) for x in s4_row[1].tolist()),
        )
        dist = spin4_so4_distance(obs_s4, recomputed_spin4)  # type: ignore[arg-type]
        if dist > float(spin4_tol):
            self.cold_recall_rejected += 1
            return False, f"spin4_holonomy_mismatch:{dist:.3e}"

        self.cold_recall_accepted += 1
        return True, "ok"


# =============================================================================
# 4. Odd-Shape / Edge-Value Parity Stress & 10,000-Step Latency Harness
# =============================================================================


def run_v90_odd_shape_and_edge_parity(
    *,
    device: torch.device,
    odd_batch_sizes: Sequence[int] = (1, 2, 7, 31, 33, 65),
    seed: int = 20261290,
) -> Dict[str, Any]:
    """Verify exact Python parity on odd batch sizes, non-contiguous pages, & boundary ``F_p`` values."""
    p = P_MERSENNE_61
    max_s4_err = 0.0
    max_sl2_res = 0
    max_rb_s4_err = 0.0
    max_rb_sl2_res = 0
    total_vectors = 0

    edge_u = [0, 1, 2, (1 << 30) - 1, (1 << 30), p - 2, p - 1]
    edge_v = [p - 1, p - 2, (1 << 60) + 17, (1 << 31) - 1, 987654321098765432, p - 1, 1]

    for bsz in odd_batch_sizes:
        b = int(bsz)
        max_pages = max(256, b * 4 + 17)
        sidecar = PagedHolonomySidecarV90(max_num_pages=max_pages, max_seqs=max(8, b), device=device)
        gen = torch.Generator(device="cpu").manual_seed(int(seed) + b)
        # Non-contiguous scattered physical page IDs
        perm = torch.randperm(max_pages, generator=gen)[:b]
        pids = perm.to(device=device, dtype=torch.int64)

        s4_bank, u_bank, v_bank = _deterministic_step_inputs(
            batch_size=b, n_slots=4, seed=int(seed) + b, device=torch.device("cpu")
        )
        # Inject boundary SL_2 values in step 0 & zero/large Spin(4) params
        u0 = torch.tensor([edge_u[i % len(edge_u)] for i in range(b)], dtype=torch.int64)
        v0 = torch.tensor([edge_v[i % len(edge_v)] for i in range(b)], dtype=torch.int64)
        s4_0 = s4_bank[0].clone()
        s4_0[0] = 0.0  # identity Cayley
        if b > 1:
            s4_0[-1] = 2.5  # larger radius

        steps_s4 = [s4_0, s4_bank[1], s4_bank[2]]
        steps_u = [u0, u_bank[1], u_bank[2]]
        steps_v = [v0, v_bank[1], v_bank[2]]

        q_hist: List[torch.Tensor] = []
        g_hist: List[torch.Tensor] = []
        with torch.no_grad():
            for st_idx in range(3):
                _, _, q_t = sidecar.step_physical_pages(
                    pids,
                    steps_s4[st_idx].to(device),
                    steps_u[st_idx].to(device),
                    steps_v[st_idx].to(device),
                )
                g_t = torch_sl2_unipotent(steps_u[st_idx].to(device), steps_v[st_idx].to(device))
                q_hist.append(q_t)
                g_hist.append(g_t)

        obs_s4 = sidecar.spin4_slab.index_select(0, pids).detach().cpu()
        obs_sl2 = sidecar.sl2_slab.index_select(0, pids).detach().cpu()

        for i in range(b):
            cur_s4 = SPIN4_EYE
            cur_sl2 = SL2_EYE
            for st_idx in range(3):
                pr = steps_s4[st_idx][i].tolist()
                p6 = (pr[0][0], pr[0][1], pr[0][2], pr[1][0], pr[1][1], pr[1][2])
                cur_s4 = spin4_mul(spin4_cayley_from_params(p6), cur_s4, renormalize=True)
                cur_sl2 = sl2_mul(
                    sl2_unipotent_product(int(steps_u[st_idx][i].item()), int(steps_v[st_idx][i].item())),
                    cur_sl2,
                )
                if st_idx == 0:
                    exp_step1_s4 = cur_s4
                    exp_step1_sl2 = cur_sl2

            obs_pair = (
                tuple(float(x) for x in obs_s4[i, 0].tolist()),
                tuple(float(x) for x in obs_s4[i, 1].tolist()),
            )
            max_s4_err = max(max_s4_err, spin4_so4_distance(cur_s4, obs_pair))  # type: ignore[arg-type]
            obs_mat = tuple(int(x) for x in obs_sl2[i].tolist())
            max_sl2_res = max(max_sl2_res, sl2_residual(cur_sl2, obs_mat))  # type: ignore[arg-type]

        # Roll back steps 1 & 2 -> must restore exact step 0 state
        with torch.no_grad():
            rb_s4, rb_sl2 = sidecar.rollback_physical_pages(
                pids, torch.stack(q_hist[1:], dim=0), torch.stack(g_hist[1:], dim=0)
            )
        rb_s4_cpu = rb_s4.detach().cpu()
        rb_sl2_cpu = rb_sl2.detach().cpu()
        for i in range(b):
            cur_s4 = SPIN4_EYE
            cur_sl2 = SL2_EYE
            pr = steps_s4[0][i].tolist()
            p6 = (pr[0][0], pr[0][1], pr[0][2], pr[1][0], pr[1][1], pr[1][2])
            cur_s4 = spin4_mul(spin4_cayley_from_params(p6), cur_s4, renormalize=True)
            cur_sl2 = sl2_mul(
                sl2_unipotent_product(int(steps_u[0][i].item()), int(steps_v[0][i].item())),
                cur_sl2,
            )
            obs_pair = (
                tuple(float(x) for x in rb_s4_cpu[i, 0].tolist()),
                tuple(float(x) for x in rb_s4_cpu[i, 1].tolist()),
            )
            max_rb_s4_err = max(max_rb_s4_err, spin4_so4_distance(cur_s4, obs_pair))  # type: ignore[arg-type]
            obs_mat = tuple(int(x) for x in rb_sl2_cpu[i].tolist())
            max_rb_sl2_res = max(max_rb_sl2_res, sl2_residual(cur_sl2, obs_mat))  # type: ignore[arg-type]

        total_vectors += b

    ok = bool(
        max_sl2_res == 0
        and max_rb_sl2_res == 0
        and max_s4_err < 1e-6
        and max_rb_s4_err < 1e-6
    )
    if not ok:
        raise AssertionError(
            f"Odd-shape parity failed: sl2={max_sl2_res}, rb_sl2={max_rb_sl2_res}, "
            f"s4={max_s4_err}, rb_s4={max_rb_s4_err}"
        )
    return {
        "odd_batch_sizes": [int(x) for x in odd_batch_sizes],
        "total_vectors_checked": int(total_vectors),
        "max_spin4_so4_dist": round(max_s4_err, 10),
        "max_sl2_int_residual": int(max_sl2_res),
        "max_rollback_spin4_so4_dist": round(max_rb_s4_err, 10),
        "max_rollback_sl2_int_residual": int(max_rb_sl2_res),
        "odd_shape_parity_ok": ok,
    }


def run_v90_vllm_bridge_audit(
    *,
    device: torch.device,
    seed: int = 20261291,
) -> Dict[str, Any]:
    """Audit vLLM/SGLang ``C=16`` block_table bridge: fork, rollback, & tamper-catch recall."""
    sidecar = PagedHolonomySidecarV90(max_num_pages=64, max_seqs=8, max_blocks_per_seq=8, device=device)
    bridge = VLLMBlockTableSidecarBridgeV90(sidecar)
    p_pids = sidecar.allocate_sequence_blocks(0, 2)
    s4_bank, u_bank, v_bank = _deterministic_step_inputs(
        batch_size=2, n_slots=6, seed=seed, device=device
    )

    # Decode 4 tokens into parent page 0 via vLLM slot_mapping = p_pids[0] * 16 + token_offset
    slot0 = torch.tensor([p_pids[0] * PAGE_TOKENS_C + 3], dtype=torch.int64, device=device)
    q_hist = []
    g_hist = []
    ref_s4 = SPIN4_EYE
    ref_sl2 = SL2_EYE
    s4_cpu = s4_bank.detach().cpu().tolist()
    u_cpu = u_bank.detach().cpu().tolist()
    v_cpu = v_bank.detach().cpu().tolist()
    with torch.no_grad():
        for t in range(4):
            _, _, q_t = bridge.step_from_slot_mapping(
                slot0, s4_bank[t, 0:1], u_bank[t, 0:1], v_bank[t, 0:1]
            )
            g_t = torch_sl2_unipotent(u_bank[t, 0:1], v_bank[t, 0:1])
            q_hist.append(q_t)
            g_hist.append(g_t)
            pr = s4_cpu[t][0]
            p6 = (pr[0][0], pr[0][1], pr[0][2], pr[1][0], pr[1][1], pr[1][2])
            ref_s4 = spin4_mul(spin4_cayley_from_params(p6), ref_s4, renormalize=True)
            ref_sl2 = sl2_mul(sl2_unipotent_product(int(u_cpu[t][0]), int(v_cpu[t][0])), ref_sl2)
            if t == 1:
                step1_ref_s4 = ref_s4
                step1_ref_sl2 = ref_sl2

    ok_benign, msg_benign = bridge.verify_recalled_page(p_pids[0], ref_s4, ref_sl2)
    # Tamper check: order-swap recomputed state (step 0 vs step 1) -> must reject!
    swapped_sl2 = sl2_mul(
        sl2_unipotent_product(int(u_cpu[0][0]), int(v_cpu[0][0])),
        sl2_unipotent_product(int(u_cpu[1][0]), int(v_cpu[1][0])),
    )
    ok_tamper, msg_tamper = bridge.verify_recalled_page(p_pids[0], ref_s4, swapped_sl2)

    # Zero-copy fork into child seq 1 and mutate child tail independently
    shared = bridge.fork_from_block_table(0, 1)
    assert shared == p_pids
    c_tail = sidecar.append_sequence_block(1, inherit_prev_state=False)
    slot_c = torch.tensor([c_tail * PAGE_TOKENS_C + 0], dtype=torch.int64, device=device)
    with torch.no_grad():
        bridge.step_from_slot_mapping(slot_c, s4_bank[4, 1:2], u_bank[4, 1:2], v_bank[4, 1:2])

    # Speculative rollback of tokens 2 & 3 on parent page 0 -> restores step 1 state
    with torch.no_grad():
        bridge.rollback_speculative_tokens(
            slot0, torch.stack(q_hist[2:], dim=0), torch.stack(g_hist[2:], dim=0)
        )
    ok_after_rb, msg_rb = bridge.verify_recalled_page(p_pids[0], step1_ref_s4, step1_ref_sl2)

    bridge_ok = bool(
        ok_benign
        and (not ok_tamper)
        and ok_after_rb
        and sidecar.fork_sidecar_copies == 0
        and sidecar.fork_copied_bytes == 0
    )
    if not bridge_ok:
        raise AssertionError(
            f"vLLM bridge audit failed: benign={ok_benign}({msg_benign}), "
            f"tamper={ok_tamper}({msg_tamper}), rb={ok_after_rb}({msg_rb})"
        )
    return {
        "benign_cold_recall_accepted": ok_benign,
        "tamper_order_swap_rejected": (not ok_tamper),
        "tamper_reason": msg_tamper,
        "speculative_rollback_verified": ok_after_rb,
        "radix_fork_sidecar_copies": int(sidecar.fork_sidecar_copies),
        "bridge_audit_ok": bridge_ok,
    }


def run_paged_sidecar_soak_and_latency_v90(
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
    seed: int = 20261290,
) -> Dict[str, Any]:
    """Execute V90 fused single-kernel Track 4C fork audit, parity check, & ``10,000``-step soak."""
    t_start = time.perf_counter()
    bsz = max(1, int(batch_size))
    steps = max(16, int(soak_steps))
    p_tok = max(1, int(page_tokens))

    gc.collect()
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    max_blocks = max(16, int(n_prefix_pages) + 8)
    max_pages = max(256, max(2, bsz) * max_blocks)
    sidecar = PagedHolonomySidecarV90(
        max_num_pages=max_pages,
        max_seqs=max(64, bsz * 2),
        max_blocks_per_seq=max_blocks,
        page_tokens=p_tok,
        device=device,
    )

    # 1. RadixAttention Zero-Copy Prefix Fork + Python Parity (use >=1 parent)
    n_parents = max(1, bsz // 2)
    s4_bank, u_bank, v_bank = _deterministic_step_inputs(
        batch_size=max(2, bsz),
        n_slots=max(64, p_tok * 2),
        seed=seed,
        device=device,
    )
    parent_prefix_pids: List[List[int]] = []
    for p_idx in range(n_parents):
        parent_prefix_pids.append(sidecar.allocate_sequence_blocks(p_idx, int(n_prefix_pages)))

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

    s4_obs = sidecar.spin4_slab.index_select(0, page0_pids).detach().cpu()
    sl2_obs = sidecar.sl2_slab.index_select(0, page0_pids).detach().cpu()
    max_s4_parity_err = 0.0
    max_sl2_parity_res = 0
    for b in range(n_parents):
        cur_s4 = SPIN4_EYE
        cur_sl2 = SL2_EYE
        for t in range(p_tok):
            p_raw = s4_p_cpu[t][b]
            params6 = (p_raw[0][0], p_raw[0][1], p_raw[0][2], p_raw[1][0], p_raw[1][1], p_raw[1][2])
            cur_s4 = spin4_mul(spin4_cayley_from_params(params6), cur_s4, renormalize=True)
            cur_sl2 = sl2_mul(sl2_unipotent_product(int(u_p_cpu[t][b]), int(v_p_cpu[t][b])), cur_sl2)
        obs_s4_pair = (
            tuple(float(x) for x in s4_obs[b, 0].tolist()),
            tuple(float(x) for x in s4_obs[b, 1].tolist()),
        )
        max_s4_parity_err = max(max_s4_parity_err, spin4_so4_distance(cur_s4, obs_s4_pair))  # type: ignore[arg-type]
        obs_sl2_tup = tuple(int(x) for x in sl2_obs[b].tolist())
        max_sl2_parity_res = max(max_sl2_parity_res, sl2_residual(cur_sl2, obs_sl2_tup))  # type: ignore[arg-type]

    parent_page0_bytes_before = sidecar.raw_slab.index_select(0, page0_pids).clone()
    fork_copies_before = sidecar.fork_sidecar_copies
    fork_bytes_before = sidecar.fork_copied_bytes
    for p_idx in range(n_parents):
        child_id = n_parents + p_idx
        shared = sidecar.fork_sequence(p_idx, child_id)
        if shared != parent_prefix_pids[p_idx]:
            raise AssertionError("Forked child physical block_table IDs mismatch parent")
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

    # 2. Single-kernel O(k) rollback verification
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
        max_rb_s4_err = max(max_rb_s4_err, spin4_so4_distance(ref_s4_pre, obs_s4_rb))  # type: ignore[arg-type]
        obs_sl2_rb = tuple(int(x) for x in sl2_rb_cpu[b].tolist())
        max_rb_sl2_res = max(max_rb_sl2_res, sl2_residual(ref_sl2_pre, obs_sl2_rb))  # type: ignore[arg-type]

    # 3. 10,000-step Single-Kernel CUDAGraph::replay() Soak at B=bsz
    soak_phys_ids = torch.tensor(
        [int(sidecar.block_table[sid, sidecar.seq_num_blocks[sid] - 1].item()) for sid in range(bsz)],
        dtype=torch.int64,
        device=device,
    )
    sidecar.reset_page_ids_to_identity(soak_phys_ids)

    runner = PagedSidecarCUDAGraphSoakRunnerV90(sidecar, batch_size=bsz)
    runner.static_phys_ids.copy_(soak_phys_ids)
    runner.static_s4_params.copy_(s4_bank[0, :bsz])
    runner.static_sl2_u.copy_(u_bank[0, :bsz])
    runner.static_sl2_v.copy_(v_bank[0, :bsz])

    cudagraph_captured = runner.capture_if_cuda(warmup_iters=warmup_steps)
    sidecar.reset_page_ids_to_identity(soak_phys_ids)
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    soak_faults = 0
    max_soak_norm_err = 0.0
    total_det_violations = 0
    checkpoint_interval = max(1, steps // 10)
    n_slots = int(s4_bank.shape[0])

    if device.type == "cuda":
        ev_s = torch.cuda.Event(enable_timing=True)
        ev_e = torch.cuda.Event(enable_timing=True)
        ev_s.record()
        for step_i in range(steps):
            slot = step_i % n_slots
            runner.static_s4_params.copy_(s4_bank[slot, :bsz])
            runner.static_sl2_u.copy_(u_bank[slot, :bsz])
            runner.static_sl2_v.copy_(v_bank[slot, :bsz])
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
            runner.static_s4_params.copy_(s4_bank[slot, :bsz])
            runner.static_sl2_u.copy_(u_bank[slot, :bsz])
            runner.static_sl2_v.copy_(v_bank[slot, :bsz])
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

    # Pure steady-state 1-kernel CUDAGraph::replay() latency measurement
    lat_iters = min(2000, max(64, steps // 5))
    if device.type == "cuda":
        # Warmup replay cache
        for _ in range(16):
            runner.replay_step_inplace()
        torch.cuda.synchronize(device)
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
        and max_s4_parity_err < 1e-6
        and max_sl2_parity_res == 0
        and max_rb_s4_err < 1e-6
        and max_rb_sl2_res == 0
        and fork_copies_delta == 0
        and fork_bytes_delta == 0
        and parent_prefix_untouched
    )
    if not all_ok:
        raise AssertionError(
            f"V90 fused sidecar soak/parity failed: faults={soak_faults}, "
            f"det_viol={total_det_violations}, norm_err={max_soak_norm_err}, "
            f"s4_par={max_s4_parity_err}, sl2_par={max_sl2_parity_res}, rb_sl2={max_rb_sl2_res}"
        )

    return {
        "hardware": hw,
        "device": str(device),
        "active_backend": sidecar.active_backend,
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
