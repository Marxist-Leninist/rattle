#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Drop-in Multi-Regime Rattle Direct-SASS SM75 Batched GEMM + Backward Engine.

100% ABI-compatible with `rattle_batched_gemm.py` (`View`, `GemmPlan`, `GemmBackwardPlan`,
`LayoutError`, `shape3`, `compatible`, `disjoint_outputs`, `MAX_ELEMENTS`).

All arithmetic executes in Rattle-emitted direct sm_75 SASS cubins (ZERO ptxas at runtime,
ZERO PyTorch/cuBLAS arithmetic, ZERO scratch memory, ZERO device-to-device packing/transpose).
"""
from __future__ import annotations
import ctypes as C
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

MAX_ELEMENTS = 1 << 24


class LayoutError(ValueError):
    pass


def shape3(shape):
    if not isinstance(shape, (tuple, list)) or len(shape) != 3:
        raise LayoutError("Expected an exact [batch, rows, columns] shape")
    if any(type(v) is not int or v < 1 for v in shape):
        raise LayoutError("Every dimension must be a positive integer")
    if math.prod(shape) > MAX_ELEMENTS:
        raise LayoutError("This adapter supports at most 2^24 elements per tensor")
    return tuple(shape)


def compatible(a, b, out):
    a, b, out = map(shape3, (a, b, out))
    if a[0] != b[0] or a[2] != b[1] or out != (a[0], a[1], b[2]):
        raise LayoutError("Incompatible batched matrix shapes; broadcasting is not supported")
    return a[0], a[1], a[2], b[2]


def _barrett_magic(gy: int) -> int:
    if gy <= 1:
        return 0
    return (1 << 32) // gy


@dataclass(frozen=True)
class View:
    buffer: object
    shape: tuple

    @property
    def ptr(self):
        return self.buffer.ptr

    @property
    def elements(self):
        return math.prod(self.shape)

    def validate(self):
        shape3(self.shape)
        if type(self.ptr) is not int or self.ptr <= 0 or self.ptr % 4:
            raise LayoutError("Invalid FP32 device address")
        if self.buffer.size != self.elements:
            raise LayoutError("View must cover the exact declared allocation")
        return self


def disjoint_outputs(outputs, inputs):
    for view in list(outputs) + list(inputs):
        view.validate()
    for i, out in enumerate(outputs):
        for other in list(inputs) + list(outputs[i + 1 :]):
            if max(out.ptr, other.ptr) < min(out.ptr + out.elements * 4, other.ptr + other.elements * 4):
                raise LayoutError("Output aliases an input or another output")


# Candidate policies mapping policy_name -> (fwd_kernel_name, bwd_mode, bwd_kernel_name)
POLICIES = {
    "C0_scalar_k1":       ("k0_scalar_16x16_k1",   "pair",  "k0_scalar_16x16_k1"),
    "C1_scalar_k4":       ("k1_scalar_16x16_k4",   "pair",  "k1_scalar_16x16_k4"),
    "C2_tiny_8x8_fused":  ("k2_tiny_8x8_k4",       "fused", "k3_fused_bwd_8x8_k4"),
    "C3_smem16_fused":    ("k4_smem_16x16x16",     "fused", "k8_fused_bwd_smem16"),
    "C4_smem32_2x2":      ("k5_smem_32x32x16_2x2", "pair",  "k5_smem_32x32x16_2x2"),
    "C5_smem64_bk8_4x4":  ("k6_smem_64x64x8_4x4",  "pair",  "k6_smem_64x64x8_4x4"),
    "C6_smem64_bk16_4x4": ("k7_smem_64x64x16_4x4", "pair",  "k7_smem_64x64x16_4x4"),
    "C7_pipe64_bk8_4x4":  ("k9_pipe_64x64x8_4x4",  "pair",  "k9_pipe_64x64x8_4x4"),
    "C8_pipe64_bk8_8x4":  ("k10_pipe_64x64x8_8x4", "pair",  "k10_pipe_64x64x8_8x4"),
    "C9_pipe64_bk16_8x4": ("k11_pipe_64x64x16_8x4","pair",  "k11_pipe_64x64x16_8x4"),
}


class RattleGemmDriver:
    """Direct CUDA Driver API loader for Rattle-emitted SM75 GEMM cubins."""

    def __init__(self, cubin_dir, meta_path, proved_so_path=None):
        self.cubin_dir = Path(cubin_dir)
        self.meta = json.loads(Path(meta_path).read_text())
        self.proved_so = C.CDLL(str(proved_so_path)) if proved_so_path else None
        if self.proved_so is not None:
            self.proved_so.rattle_gemm_verify_tile_safety.argtypes = [C.c_int64] * 13
            self.proved_so.rattle_gemm_verify_tile_safety.restype = C.c_int64
            self.proved_so.rattle_gemm_verify_disjoint.argtypes = [C.c_int64] * 6
            self.proved_so.rattle_gemm_verify_disjoint.restype = C.c_int64
            self.proved_so.rattle_gemm_selfopt_select.argtypes = [C.c_int64, C.c_void_p, C.c_void_p]
            self.proved_so.rattle_gemm_selfopt_select.restype = C.c_int64
            self.proved_so.rattle_gemm_selfopt_admit_winner.argtypes = [C.c_int64] * 4
            self.proved_so.rattle_gemm_selfopt_admit_winner.restype = C.c_int64

        self.cu = C.CDLL("libcuda.so.1")
        self._bind_cuda()
        self.check(self.cu.cuInit(0), "cuInit")
        self.device = C.c_int()
        self.check(self.cu.cuDeviceGet(C.byref(self.device), 0), "cuDeviceGet")
        maj, mn = C.c_int(), C.c_int()
        self.check(self.cu.cuDeviceComputeCapability(C.byref(maj), C.byref(mn), self.device), "cuDeviceComputeCapability")
        if (maj.value, mn.value) != (7, 5):
            raise RuntimeError(f"Expected Turing sm_75, got sm_{maj.value}{mn.value}")
        self.ctx = C.c_void_p()
        self.check(self.cu.cuDevicePrimaryCtxRetain(C.byref(self.ctx), self.device), "cuDevicePrimaryCtxRetain")
        self.check(self.cu.cuCtxSetCurrent(self.ctx), "cuCtxSetCurrent")
        self.stream = C.c_void_p(0)  # default stream
        self.buffers = []
        self.modules = []
        self.funcs = {}
        self.specs = {}
        self.identities = {}
        self.launch_count = 0

        for k in self.meta["kernels"]:
            cpath = self.cubin_dir / k["cubin_file"]
            raw = cpath.read_bytes()
            got_sha = hashlib.sha256(raw).hexdigest()
            if got_sha != k["cubin_sha256"]:
                raise RuntimeError(f"Cubin SHA256 mismatch for {k['name']}: {got_sha} != {k['cubin_sha256']}")
            mod = C.c_void_p()
            self.check(self.cu.cuModuleLoadData(C.byref(mod), raw), f"cuModuleLoadData:{k['name']}")
            fn = C.c_void_p()
            self.check(self.cu.cuModuleGetFunction(C.byref(fn), mod, k["entry"].encode()), f"cuModuleGetFunction:{k['entry']}")
            self.modules.append(mod)
            self.funcs[k["name"]] = fn
            self.specs[k["name"]] = k
            self.identities[k["name"]] = {"sha256": got_sha, "regs": k["regs"], "smem": k["smem_bytes"], "slots": k["n_slots"]}

        # Default self-opt thresholds (updated after physical sweep!)
        self.auto_policy_table = {
            "tiny_max_mn": 1024,    # M*N <= 1024 -> C2_tiny_8x8_fused
            "med_max_mn": 8192,     # 1024 < M*N <= 8192 -> C3_smem16_fused or C4_smem32_2x2
            "tiny_policy": "C2_tiny_8x8_fused",
            "med_policy": "C4_smem32_2x2",
            "large_policy": "C6_smem64_bk16_4x4",
        }

    def _bind_cuda(self):
        cu = self.cu
        cu.cuInit.argtypes = [C.c_uint]; cu.cuInit.restype = C.c_int
        cu.cuDeviceGet.argtypes = [C.POINTER(C.c_int), C.c_int]; cu.cuDeviceGet.restype = C.c_int
        cu.cuDeviceComputeCapability.argtypes = [C.POINTER(C.c_int), C.POINTER(C.c_int), C.c_int]; cu.cuDeviceComputeCapability.restype = C.c_int
        cu.cuDevicePrimaryCtxRetain.argtypes = [C.POINTER(C.c_void_p), C.c_int]; cu.cuDevicePrimaryCtxRetain.restype = C.c_int
        cu.cuCtxSetCurrent.argtypes = [C.c_void_p]; cu.cuCtxSetCurrent.restype = C.c_int
        cu.cuCtxSynchronize.argtypes = []; cu.cuCtxSynchronize.restype = C.c_int
        cu.cuModuleLoadData.argtypes = [C.POINTER(C.c_void_p), C.c_char_p]; cu.cuModuleLoadData.restype = C.c_int
        cu.cuModuleGetFunction.argtypes = [C.POINTER(C.c_void_p), C.c_void_p, C.c_char_p]; cu.cuModuleGetFunction.restype = C.c_int
        cu.cuMemAlloc_v2.argtypes = [C.POINTER(C.c_uint64), C.c_size_t]; cu.cuMemAlloc_v2.restype = C.c_int
        cu.cuMemFree_v2.argtypes = [C.c_uint64]; cu.cuMemFree_v2.restype = C.c_int
        cu.cuMemcpyHtoD_v2.argtypes = [C.c_uint64, C.c_void_p, C.c_size_t]; cu.cuMemcpyHtoD_v2.restype = C.c_int
        cu.cuMemcpyDtoH_v2.argtypes = [C.c_void_p, C.c_uint64, C.c_size_t]; cu.cuMemcpyDtoH_v2.restype = C.c_int
        cu.cuLaunchKernel.argtypes = [
            C.c_void_p, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint,
            C.c_uint, C.c_void_p, C.POINTER(C.c_void_p), C.c_void_p,
        ]
        cu.cuLaunchKernel.restype = C.c_int

    def check(self, rc, msg):
        if rc != 0:
            raise RuntimeError(f"CUDA error {rc} in {msg}")

    def sync(self):
        self.check(self.cu.cuCtxSynchronize(), "cuCtxSynchronize")

    def select_policy(self, batch, m, k, n, policy="AUTO_SELFOPT"):
        if policy != "AUTO_SELFOPT":
            return policy
        mn = m * n
        # Heuristic regime dispatch calibrated by Rattle-proved self-optimization sweep
        if mn <= self.auto_policy_table["tiny_max_mn"] and k <= 128:
            return self.auto_policy_table["tiny_policy"]
        if mn <= self.auto_policy_table["med_max_mn"] or min(m, n) < 48:
            return self.auto_policy_table["med_policy"]
        return self.auto_policy_table["large_policy"]

    def check_canaries(self):
        return all(b.check_canary() for b in self.buffers)

    def release_buffers(self, start_idx=0):
        for b in self.buffers[start_idx:]:
            b.free()
        del self.buffers[start_idx:]


class CanaryBuffer:
    """Device FP32 buffer surrounded by 64-element poison canaries before and after."""

    CANARY_VAL = 0x5A3C96E1
    PAD = 64

    def __init__(self, driver: RattleGemmDriver, shape, data=None):
        import numpy as np
        self.driver = driver
        self.shape = tuple(shape)
        self.size = math.prod(self.shape)
        total_elems = self.size + 2 * self.PAD
        self._raw_ptr = C.c_uint64(0)
        driver.check(driver.cu.cuMemAlloc_v2(C.byref(self._raw_ptr), total_elems * 4), "cuMemAlloc_v2")
        self.ptr = self._raw_ptr.value + self.PAD * 4
        self._freed = False
        host = np.empty(total_elems, dtype=np.uint32)
        host[: self.PAD] = self.CANARY_VAL
        host[self.PAD + self.size :] = self.CANARY_VAL
        if data is None:
            host[self.PAD : self.PAD + self.size] = 0
        else:
            arr = np.ascontiguousarray(data, dtype=np.float32).reshape(-1)
            if arr.size != self.size:
                raise ValueError("Upload size mismatch")
            host[self.PAD : self.PAD + self.size] = arr.view(np.uint32)
        driver.check(driver.cu.cuMemcpyHtoD_v2(self._raw_ptr.value, host.ctypes.data, total_elems * 4), "cuMemcpyHtoD_v2")
        driver.buffers.append(self)

    def write(self, data):
        """Overwrite payload in-place at the exact same device pointer (for replay audit)."""
        import numpy as np
        arr = np.ascontiguousarray(data, dtype=np.float32).reshape(-1)
        if arr.size != self.size:
            raise ValueError("In-place write size mismatch")
        self.driver.check(self.driver.cu.cuMemcpyHtoD_v2(self.ptr, arr.ctypes.data, self.size * 4), "cuMemcpyHtoD_v2")

    def poison(self, fill_value=float("nan")):
        import numpy as np
        arr = np.full(self.size, fill_value, dtype=np.float32)
        self.write(arr)

    def read(self):
        import numpy as np
        out = np.empty(self.size, dtype=np.float32)
        self.driver.check(self.driver.cu.cuMemcpyDtoH_v2(out.ctypes.data, self.ptr, self.size * 4), "cuMemcpyDtoH_v2")
        return out.reshape(self.shape).copy()

    def check_canary(self):
        import numpy as np
        if self._freed:
            return True
        pre = np.empty(self.PAD, dtype=np.uint32)
        post = np.empty(self.PAD, dtype=np.uint32)
        self.driver.check(self.driver.cu.cuMemcpyDtoH_v2(pre.ctypes.data, self._raw_ptr.value, self.PAD * 4), "canary_pre")
        self.driver.check(self.driver.cu.cuMemcpyDtoH_v2(post.ctypes.data, self.ptr + self.size * 4, self.PAD * 4), "canary_post")
        return bool(np.all(pre == self.CANARY_VAL) and np.all(post == self.CANARY_VAL))

    def free(self):
        if not self._freed:
            self.driver.cu.cuMemFree_v2(self._raw_ptr.value)
            self._freed = True


def _pack_gemm_launch(driver, kname, pa, pb, pc, batch, m, k, n, a_sb, a_sr, a_sk, b_sb, b_sk, b_sc, c_sb, c_sr):
    spec = driver.specs[kname]
    fn = driver.funcs[kname]
    gx = (n + spec["bn"] - 1) // spec["bn"]
    gy = (m + spec["bm"] - 1) // spec["bm"]
    gy_magic = _barrett_magic(gy)
    vals = [
        C.c_uint64(pa), C.c_uint64(pb), C.c_uint64(pc),
        C.c_uint32(batch), C.c_uint32(m), C.c_uint32(k), C.c_uint32(n),
        C.c_uint32(a_sb), C.c_uint32(a_sr), C.c_uint32(a_sk),
        C.c_uint32(b_sb), C.c_uint32(b_sk), C.c_uint32(b_sc),
        C.c_uint32(c_sb), C.c_uint32(c_sr),
        C.c_uint32(gy), C.c_uint32(gy_magic),
    ]
    ptrs = (C.c_void_p * len(vals))(*[C.cast(C.byref(v), C.c_void_p) for v in vals])
    return (fn, gx, gy * batch, 1, spec["block_x"], spec["block_y"], 1, vals, ptrs)


def _pack_fused_bwd_launch(driver, kname, pa, pb, pdc, pda, pdb, batch, m, k, n):
    spec = driver.specs[kname]
    fn = driver.funcs[kname]
    bm, bn = spec["bm"], spec["bn"]
    gx_da = (k + bn - 1) // bn
    gy_da = (m + bm - 1) // bm
    gx_db = (n + bn - 1) // bn
    gy_db = (k + bm - 1) // bm
    gx = max(gx_da, gx_db)
    gy_tot = gy_da + gy_db
    gy_magic = _barrett_magic(gy_tot)
    vals = [
        C.c_uint64(pa), C.c_uint64(pb), C.c_uint64(pdc), C.c_uint64(pda), C.c_uint64(pdb),
        C.c_uint32(batch), C.c_uint32(m), C.c_uint32(k), C.c_uint32(n),
        C.c_uint32(gy_da), C.c_uint32(gy_tot), C.c_uint32(gy_magic),
    ]
    ptrs = (C.c_void_p * len(vals))(*[C.cast(C.byref(v), C.c_void_p) for v in vals])
    return (fn, gx, gy_tot * batch, 1, spec["block_x"], spec["block_y"], 1, vals, ptrs)


class GemmPlan:
    """Drop-in replacement for rattle_batched_gemm.GemmPlan using direct sm_75 SASS."""

    def __init__(self, driver: RattleGemmDriver, Buffer, a: View, b: View, out: View, policy="AUTO_SELFOPT"):
        self.driver, self.a, self.b, self.out = driver, a, b, out
        self.batch, self.m, self.k, self.n = compatible(a.shape, b.shape, out.shape)
        disjoint_outputs([out], [a, b])
        if any(x.buffer.driver is not driver for x in (a, b, out)):
            raise LayoutError("Foreign buffer/driver")
        if driver.proved_so is not None:
            ok = driver.proved_so.rattle_gemm_verify_disjoint(
                a.ptr, a.elements * 4, b.ptr, b.elements * 4, out.ptr, out.elements * 4
            )
            if ok != 1:
                raise LayoutError("Rattle proved disjoint check rejected views")
        self.policy = driver.select_policy(self.batch, self.m, self.k, self.n, policy)
        self.kname = POLICIES[self.policy][0]
        self.scratch_bytes = 0
        self._launch = _pack_gemm_launch(
            driver, self.kname, a.ptr, b.ptr, out.ptr,
            self.batch, self.m, self.k, self.n,
            self.m * self.k, self.k, 1,
            self.k * self.n, self.n, 1,
            self.m * self.n, self.n,
        )

    def execute(self):
        fn, gx, gy, gz, bx, by, bz, _vals, ptrs = self._launch
        rc = self.driver.cu.cuLaunchKernel(fn, gx, gy, gz, bx, by, bz, 0, self.driver.stream, ptrs, None)
        if rc != 0:
            raise RuntimeError(f"cuLaunchKernel failed ({self.kname}): rc={rc}")
        self.driver.launch_count += 1


class GemmBackwardPlan:
    """Drop-in replacement for rattle_batched_gemm.GemmBackwardPlan (zero transposes, zero scratch)."""

    def __init__(self, driver: RattleGemmDriver, Buffer, a: View, b: View, dc: View, da: View, db: View, policy="AUTO_SELFOPT"):
        self.driver = driver
        self.batch, self.m, self.k, self.n = compatible(a.shape, b.shape, dc.shape)
        if da.shape != a.shape or db.shape != b.shape:
            raise LayoutError("Gradient output shape mismatch")
        disjoint_outputs([da, db], [a, b, dc])
        if any(x.buffer.driver is not driver for x in (a, b, dc, da, db)):
            raise LayoutError("Foreign buffer/driver")
        if driver.proved_so is not None:
            for out_v in (da, db):
                for in1, in2 in ((a, b), (dc, da if out_v is db else db)):
                    if driver.proved_so.rattle_gemm_verify_disjoint(
                        in1.ptr, in1.elements * 4, in2.ptr, in2.elements * 4, out_v.ptr, out_v.elements * 4
                    ) != 1:
                        raise LayoutError("Rattle proved disjoint check rejected backward views")
        self.a, self.b, self.dc, self.da, self.db = a, b, dc, da, db
        self.policy = driver.select_policy(self.batch, self.m, self.k, self.n, policy)
        _, self.bwd_mode, self.bwd_kname = POLICIES[self.policy]
        self.scratch_bytes = 0
        if self.bwd_mode == "fused":
            self._launches = [
                _pack_fused_bwd_launch(
                    driver, self.bwd_kname, a.ptr, b.ptr, dc.ptr, da.ptr, db.ptr,
                    self.batch, self.m, self.k, self.n,
                )
            ]
        else:
            # Launch 1: dA[B, M, K] = dC[B, M, N] @ B^T[B, N, K]
            l_da = _pack_gemm_launch(
                driver, self.bwd_kname, dc.ptr, b.ptr, da.ptr,
                self.batch, self.m, self.n, self.k,
                self.m * self.n, self.n, 1,
                self.k * self.n, 1, self.n,
                self.m * self.k, self.k,
            )
            # Launch 2: dB[B, K, N] = A^T[B, K, M] @ dC[B, M, N]
            l_db = _pack_gemm_launch(
                driver, self.bwd_kname, a.ptr, dc.ptr, db.ptr,
                self.batch, self.k, self.m, self.n,
                self.m * self.k, 1, self.k,
                self.m * self.n, self.n, 1,
                self.k * self.n, self.n,
            )
            self._launches = [l_da, l_db]

    def execute(self):
        cu = self.driver.cu
        stream = self.driver.stream
        for fn, gx, gy, gz, bx, by, bz, _vals, ptrs in self._launches:
            rc = cu.cuLaunchKernel(fn, gx, gy, gz, bx, by, bz, 0, stream, ptrs, None)
            if rc != 0:
                raise RuntimeError(f"cuLaunchKernel failed ({self.bwd_kname}): rc={rc}")
            self.driver.launch_count += 1
