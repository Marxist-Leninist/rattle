#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""CUDA Driver API adapter for checked_launch; no runtime code generation.

Artifact hashes and Rattle integer predicates are checked before module loading
or launch. CUDA API observations and this Python binding remain trusted/tested
components. Callers must keep storage and stream identities stable until sync.
"""
from __future__ import annotations
import ctypes as C
from checked_launch import BoundImage, Buffer, LaunchRejected, NativeContracts, integer, prepare_launch


class CudaError(RuntimeError):
    pass


class CheckedCudaKernel:
    def __init__(self, image: BoundImage, native: NativeContracts, *, driver=None):
        # Revalidate construction, so no caller-created mutable image reaches CUDA.
        self.image = BoundImage.verify(image.spec, image.data)
        self.native = native
        self.cu = driver if driver is not None else C.CDLL("libcuda.so.1")
        self.closed = False
        self.prepared = []
        ptr = C.c_void_p
        for name, args in {
            "cuCtxGetCurrent": [C.POINTER(ptr)], "cuCtxGetDevice": [C.POINTER(C.c_int)],
            "cuDeviceComputeCapability": [C.POINTER(C.c_int), C.POINTER(C.c_int), C.c_int],
            "cuModuleLoadData": [C.POINTER(ptr), ptr],
            "cuModuleGetFunction": [C.POINTER(ptr), ptr, C.c_char_p],
            "cuModuleUnload": [ptr], "cuFuncGetAttribute": [C.POINTER(C.c_int), C.c_int, ptr],
            "cuPointerGetAttribute": [ptr, C.c_int, C.c_uint64],
            "cuMemGetAddressRange_v2": [C.POINTER(C.c_uint64), C.POINTER(C.c_size_t), C.c_uint64],
            "cuLaunchKernel": [ptr, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint,
                               C.c_uint, ptr, C.POINTER(ptr), C.POINTER(ptr)],
            "cuStreamSynchronize": [ptr],
        }.items():
            fn = getattr(self.cu, name)
            fn.argtypes, fn.restype = args, C.c_int
        if hasattr(self.cu, "cuFuncGetParamInfo"):
            self.cu.cuFuncGetParamInfo.argtypes = [ptr, C.c_size_t, C.POINTER(C.c_size_t), C.POINTER(C.c_size_t)]
            self.cu.cuFuncGetParamInfo.restype = C.c_int
        self.context = ptr()
        self.check(self.cu.cuCtxGetCurrent(C.byref(self.context)), "current context")
        if not self.context.value:
            raise LaunchRejected("A current CUDA context is required")
        dev, major, minor = C.c_int(), C.c_int(), C.c_int()
        self.check(self.cu.cuCtxGetDevice(C.byref(dev)), "context device")
        self.check(self.cu.cuDeviceComputeCapability(C.byref(major), C.byref(minor), dev), "compute capability")
        if 10 * major.value + minor.value != image.spec.sm:
            raise LaunchRejected("This cubin is qualified only for the pinned GPU architecture")
        self.device = dev.value
        self.module, self.function = ptr(), ptr()
        self.image_storage = C.create_string_buffer(image.data)
        self.check(self.cu.cuModuleLoadData(C.byref(self.module), C.cast(self.image_storage, ptr)), "module load")
        try:
            self.check(self.cu.cuModuleGetFunction(C.byref(self.function), self.module, image.spec.entry.encode("ascii")), "kernel lookup")
            attrs = {}
            for name, key in (("max_threads", 0), ("static_shared", 1), ("local_bytes", 3), ("registers", 4), ("binary_sm", 6)):
                value = C.c_int()
                self.check(self.cu.cuFuncGetAttribute(C.byref(value), key, self.function), name)
                attrs[name] = value.value
            if attrs["max_threads"] < image.spec.block_x or attrs["binary_sm"] != image.spec.sm:
                raise LaunchRejected("Driver kernel geometry/architecture mismatch")
            if attrs["static_shared"] != image.spec.static_shared_bytes or attrs["registers"] != image.spec.registers:
                raise LaunchRejected("Driver resource metadata differs from the pinned manifest")
            if attrs["local_bytes"] != 0:
                raise LaunchRejected("Unexpected kernel local memory")
            self.parameter_layout_checked = hasattr(self.cu, "cuFuncGetParamInfo")
            if self.parameter_layout_checked:
                for i, (offset, size) in enumerate(zip(image.spec.parameter_offsets, image.spec.parameter_sizes)):
                    actual_offset, actual_size = C.c_size_t(), C.c_size_t()
                    self.check(self.cu.cuFuncGetParamInfo(self.function, i, C.byref(actual_offset), C.byref(actual_size)), "parameter layout")
                    if (actual_offset.value, actual_size.value) != (offset, size):
                        raise LaunchRejected("Driver parameter ABI differs from the pinned manifest")
            self.driver_observations = {**attrs, "parameter_layout_checked": self.parameter_layout_checked}
        except BaseException as validation_error:
            rc = self.cu.cuModuleUnload(self.module)
            if rc != 0:
                cleanup_error = CudaError(f"Kernel validation failed ({validation_error}); CUDA cleanup unload returned {rc}")
                # Retain a reachable module/context for an explicit close retry.
                cleanup_error.kernel = self
                raise cleanup_error from validation_error
            self.closed = True
            raise

    @staticmethod
    def check(rc, operation):
        if rc != 0:
            raise CudaError(f"CUDA {operation} returned {rc}")

    def require_context(self):
        if self.closed:
            raise LaunchRejected("Kernel module is closed")
        actual = C.c_void_p()
        self.check(self.cu.cuCtxGetCurrent(C.byref(actual)), "current context")
        if actual.value != self.context.value:
            raise LaunchRejected("CUDA context changed after preparation")

    def prepare(self, rows, columns, buffers, *, causal=0, stream=0, grid_x=None, block=(256, 1, 1)):
        plan = prepare_launch(self.native, self.image, rows, columns, tuple(buffers), causal=causal, grid_x=grid_x, block=block)
        integer(stream, "stream")
        self.require_context()
        for buf in plan.buffers:
            if buf.owner is None:
                raise LaunchRejected("A strong allocation-owner reference is required")
            alloc_base, alloc_size = C.c_uint64(), C.c_size_t()
            self.check(self.cu.cuMemGetAddressRange_v2(C.byref(alloc_base), C.byref(alloc_size), buf.address), "allocation extent")
            if not (alloc_base.value <= buf.address and buf.address + buf.capacity_bytes <= alloc_base.value + alloc_size.value):
                raise LaunchRejected("Declared device span exceeds the driver allocation")
            owner_context = C.c_void_p()
            self.check(self.cu.cuPointerGetAttribute(C.byref(owner_context), 1, buf.address), "pointer context")
            if owner_context.value != self.context.value:
                raise LaunchRejected("Buffer belongs to a different CUDA context")
        prepared = PreparedCudaLaunch(self, plan, stream)
        self.prepared.append(prepared)
        return prepared

    def close(self):
        if self.closed:
            return
        self.require_context()
        for prepared in tuple(self.prepared):
            prepared.close()
        self.check(self.cu.cuModuleUnload(self.module), "module unload")
        self.closed = True


class PreparedCudaLaunch:
    def __init__(self, kernel, plan, stream):
        self.kernel, self.plan, self.stream = kernel, plan, C.c_void_p(stream)
        self.closed, self.pending = False, False
        self.parameters = plan.c_parameters()
        self.argv = (C.c_void_p * len(self.parameters))(*[C.cast(C.byref(p), C.c_void_p) for p in self.parameters])

    def launch(self, *, synchronize=True):
        if self.closed:
            raise LaunchRejected("Prepared launch is closed")
        if self.plan.noop:
            return
        k = self.kernel
        k.require_context()
        k.check(k.cu.cuLaunchKernel(k.function, self.plan.grid_x, 1, 1,
                                 k.image.spec.block_x, 1, 1, 0, self.stream,
                                 self.argv, None), "kernel launch")
        self.pending = True
        if synchronize:
            self.synchronize()

    def synchronize(self):
        if self.pending:
            self.kernel.require_context()
            self.kernel.check(self.kernel.cu.cuStreamSynchronize(self.stream), "stream completion")
            self.pending = False

    def close(self):
        if not self.closed:
            self.synchronize()
            self.kernel.prepared.remove(self)
            self.closed = True
