#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Pinned sm_75 V2 cubins in first-order PyTorch autograd.

This is a Python/ctypes integration, not an extension of the V1 formal proof.
Importing this module neither imports PyTorch nor initializes CUDA.
"""
from __future__ import annotations

import ctypes as C
import hashlib
import json
import re
from pathlib import Path

METADATA_SHA256 = "3979440ce55f3b3fb7a5f9eea33f94849f83eb90e402cd4d792db28347c3b000"
EMITTER_SHA256 = "7f4f4507d11dd53229247c7f2a63a4baecfadff2f91430da31fc477bc8896f97"
EXPECTED_SM = 75


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def verify_inputs(input_dir):
    """Validate all bytes before any CUDA module load; metadata pins all 12 hashes."""
    root = Path(input_dir).resolve()
    raw = (root / "rattle_emitted_v2_meta.json").read_bytes()
    if sha256(raw) != METADATA_SHA256:
        raise ValueError("Metadata differs from the pinned V2 release")
    meta = json.loads(raw)
    if meta["proved_so_sha256"] != EMITTER_SHA256:
        raise ValueError("Unexpected emitter provenance")
    if [k["id"] for k in meta["kernels"]] != list(range(12)):
        raise ValueError("Expected exactly the 12 pinned kernel IDs")
    images = []
    hashes = {}
    for spec in meta["kernels"]:
        path = root / "cubins" / spec["cubin_file"]
        data = path.read_bytes()
        digest = sha256(data)
        if digest != spec["cubin_sha256"] or len(data) != spec["cubin_bytes"]:
            raise ValueError(f"Pinned cubin mismatch: {spec['cubin_file']}")
        start, length = spec["text_offset"], spec["text_bytes"]
        if sha256(data[start:start + length]) != spec["text_sha256"]:
            raise ValueError("Pinned SASS section mismatch")
        hashes[spec["cubin_file"]] = digest
        images.append((spec, data))
    return images, {"metadata_sha256": sha256(raw), "input_cubin_sha256": hashes,
                    "emitter_library_sha256_from_metadata": EMITTER_SHA256,
                    "native_emitter_library_executed": False}


def launch_geometry(rows, columns, aligned16):
    if type(rows) is not int or type(columns) is not int:
        raise ValueError("Rows and columns must be integers")
    if not 0 <= rows <= 0x7fffffff or not 1 <= columns <= 8192:
        raise ValueError("Shape outside this integration's declared domain")
    if rows * columns > 0xffffffff:
        raise ValueError("Element count exceeds the conservative uint32 domain")
    if not aligned16 or columns % 4:
        regime = 5
    elif columns <= 32:
        regime = 0
    elif columns <= 128:
        regime = 1
    elif columns <= 256:
        regime = 2
    elif columns <= 512:
        regime = 3
    elif columns <= 4096:
        regime = 4
    else:
        regime = 5
    rows_per_cta = (16, 8, 4, 4, 1, 1)[regime]
    return regime, (rows + rows_per_cta - 1) // rows_per_cta


class RattleSoftmaxRuntime:
    """One pinned CUDA context; each launch uses the current PyTorch stream.

    The caller must establish ordinary PyTorch cross-stream dependencies, avoid
    concurrent mutation/freeing, and close only after graphs have finished.
    record_stream preserves allocator lifetimes, not data dependencies.
    """

    def __init__(self, input_dir, torch_module, *, device=0, driver=None):
        self.torch = torch_module
        self.device = int(device)
        self.images, self.provenance = verify_inputs(input_dir)
        self.modules = {}
        self.streams = {}
        self.closed = False
        self.launch_counts = {"fwd": 0, "bwd": 0, "by_kernel_id": {str(i): 0 for i in range(12)}}
        self.observations = {}
        self.cu = driver if driver is not None else C.CDLL("libcuda.so.1")
        ptr = C.c_void_p
        signatures = {
            "cuCtxGetCurrent": [C.POINTER(ptr)],
            "cuCtxGetDevice": [C.POINTER(C.c_int)],
            "cuDeviceComputeCapability": [C.POINTER(C.c_int), C.POINTER(C.c_int), C.c_int],
            "cuModuleLoadData": [C.POINTER(ptr), ptr],
            "cuModuleGetFunction": [C.POINTER(ptr), ptr, C.c_char_p],
            "cuModuleUnload": [ptr],
            "cuFuncGetAttribute": [C.POINTER(C.c_int), C.c_int, ptr],
            "cuPointerGetAttribute": [ptr, C.c_int, C.c_uint64],
            "cuMemGetAddressRange_v2": [C.POINTER(C.c_uint64), C.POINTER(C.c_size_t), C.c_uint64],
            "cuLaunchKernel": [ptr, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint,
                               C.c_uint, C.c_uint, ptr, C.POINTER(ptr), C.POINTER(ptr)],
            "cuStreamSynchronize": [ptr],
        }
        for name, signature in signatures.items():
            function = getattr(self.cu, name)
            function.argtypes, function.restype = signature, C.c_int
        if hasattr(self.cu, "cuFuncGetParamInfo"):
            self.cu.cuFuncGetParamInfo.argtypes = [ptr, C.c_size_t, C.POINTER(C.c_size_t), C.POINTER(C.c_size_t)]
            self.cu.cuFuncGetParamInfo.restype = C.c_int
        if hasattr(self.cu, "cuStreamGetCtx"):
            self.cu.cuStreamGetCtx.argtypes = [ptr, C.POINTER(ptr)]
            self.cu.cuStreamGetCtx.restype = C.c_int
        self.context = ptr()
        self.check(self.cu.cuCtxGetCurrent(C.byref(self.context)), "current context")
        if not self.context.value:
            raise RuntimeError("Initialize PyTorch CUDA before loading cubins")
        dev, major, minor = C.c_int(), C.c_int(), C.c_int()
        self.check(self.cu.cuCtxGetDevice(C.byref(dev)), "context device")
        self.check(self.cu.cuDeviceComputeCapability(C.byref(major), C.byref(minor), dev), "architecture")
        if dev.value != self.device or major.value * 10 + minor.value != EXPECTED_SM:
            raise RuntimeError("Context device/architecture differs from the pinned sm_75 target")
        try:
            for spec, data in self.images:
                module, function = ptr(), ptr()
                image = C.create_string_buffer(data)
                self.check(self.cu.cuModuleLoadData(C.byref(module), C.cast(image, ptr)), "module load")
                self.modules[spec["id"]] = (module, function, spec, image)
                self.check(self.cu.cuModuleGetFunction(C.byref(function), module, spec["entry"].encode("ascii")), "function lookup")
                attrs = {}
                for name, key in (("max_threads", 0), ("static_shared", 1), ("local_bytes", 3), ("registers", 4), ("binary_sm", 6)):
                    value = C.c_int()
                    self.check(self.cu.cuFuncGetAttribute(C.byref(value), key, function), name)
                    attrs[name] = value.value
                registers = int(re.search(r"Used (\d+) registers", spec["ptxas_info"]).group(1))
                shared_match = re.search(r"(\d+) bytes smem", spec["ptxas_info"])
                shared = int(shared_match.group(1)) if shared_match else 0
                if (attrs["max_threads"] < spec["block_x"] or attrs["binary_sm"] != EXPECTED_SM
                        or attrs["registers"] != registers or attrs["static_shared"] != shared
                        or attrs["local_bytes"] != 0):
                    raise RuntimeError(f"Driver attributes differ for kernel {spec['id']}: {attrs}")
                layout = [(0, 8), (8, 8), (16, 4), (20, 4), (24, 4)] if spec["direction"] == "fwd" else [(0, 8), (8, 8), (16, 8), (24, 4), (28, 4)]
                attrs["parameter_layout_checked"] = hasattr(self.cu, "cuFuncGetParamInfo")
                if attrs["parameter_layout_checked"]:
                    for i, expected in enumerate(layout):
                        offset, size = C.c_size_t(), C.c_size_t()
                        self.check(self.cu.cuFuncGetParamInfo(function, i, C.byref(offset), C.byref(size)), "parameter layout")
                        if (offset.value, size.value) != expected:
                            raise RuntimeError("Unexpected kernel parameter ABI")
                self.observations[str(spec["id"])] = attrs
        except BaseException as error:
            cleanup = []
            for module, _, _, _ in self.modules.values():
                rc = self.cu.cuModuleUnload(module)
                if rc:
                    cleanup.append(rc)
            self.closed = True
            if cleanup:
                raise RuntimeError(f"Initialization failed: {error}; module cleanup errors: {cleanup}") from error
            raise

    @staticmethod
    def check(rc, name):
        if rc != 0:
            raise RuntimeError(f"CUDA {name} returned {rc}")

    def require_context(self):
        if self.closed:
            raise RuntimeError("Rattle runtime has been closed")
        actual = C.c_void_p()
        self.check(self.cu.cuCtxGetCurrent(C.byref(actual)), "current context")
        if actual.value != self.context.value:
            raise RuntimeError("CUDA context drift")

    def validate_tensor(self, tensor, shape):
        t = self.torch
        if (not isinstance(tensor, t.Tensor) or tensor.dtype != t.float32 or not tensor.is_cuda
                or tensor.device.index != self.device or tuple(tensor.shape) != tuple(shape)
                or not tensor.is_contiguous()):
            raise ValueError("Expected a contiguous, same-device FP32 tensor of the declared shape")
        size = tensor.numel() * tensor.element_size()
        address = tensor.data_ptr()
        if size and (address <= 0 or address % 4 or address + size > 0xffffffffffffffff):
            raise ValueError("Invalid FP32 device address/span")
        storage = tensor.untyped_storage()
        if address < storage.data_ptr() or address + size > storage.data_ptr() + storage.nbytes():
            raise ValueError("Tensor exceeds its live storage")
        if not size:
            return address, size
        base, extent, context = C.c_uint64(), C.c_size_t(), C.c_void_p()
        self.check(self.cu.cuMemGetAddressRange_v2(C.byref(base), C.byref(extent), address), "allocation extent")
        if address < base.value or address + size > base.value + extent.value:
            raise ValueError("Tensor exceeds its driver allocation")
        self.check(self.cu.cuPointerGetAttribute(C.byref(context), 1, address), "pointer context")
        if context.value != self.context.value:
            raise ValueError("Tensor belongs to a different CUDA context")
        return address, size

    def launch(self, direction, tensors):
        self.require_context()
        if direction not in ("fwd", "bwd") or len(tensors) != (2 if direction == "fwd" else 3):
            raise ValueError("Invalid launch direction/argument count")
        if tensors[0].ndim != 2:
            raise ValueError("Launch tensors must be matrices")
        rows, columns = map(int, tensors[0].shape)
        spans = [self.validate_tensor(tensor, (rows, columns)) for tensor in tensors]
        regime, grid = launch_geometry(rows, columns, all(address % 16 == 0 for address, _ in spans))
        output_start, output_size = spans[-1]
        if any(output_start < address + size and address < output_start + output_size
               for address, size in spans[:-1]):
            raise ValueError("Output must not overlap any input")
        if rows == 0:
            return
        stream = self.torch.cuda.current_stream(self.device)
        if stream.device.index != self.device:
            raise RuntimeError("Current stream belongs to another device")
        stream_handle = C.c_void_p(stream.cuda_stream)
        if hasattr(self.cu, "cuStreamGetCtx"):
            stream_context = C.c_void_p()
            self.check(self.cu.cuStreamGetCtx(stream_handle, C.byref(stream_context)), "stream context")
            if stream_context.value != self.context.value:
                raise RuntimeError("Current stream belongs to another context")
        for tensor in tensors:
            tensor.record_stream(stream)
        kid = regime + (6 if direction == "bwd" else 0)
        _, function, spec, _ = self.modules[kid]
        params = [C.c_uint64(address) for address, _ in spans] + [C.c_uint32(rows), C.c_uint32(columns)]
        if direction == "fwd":
            params.append(C.c_uint32(0))  # No causal mask in this experiment.
        argv = (C.c_void_p * len(params))(*[C.cast(C.byref(value), C.c_void_p) for value in params])
        self.check(self.cu.cuLaunchKernel(function, grid, 1, 1, spec["block_x"], 1, 1,
                                        0, stream_handle, argv, None), "kernel launch")
        self.streams[int(stream.cuda_stream)] = stream
        self.launch_counts[direction] += 1
        self.launch_counts["by_kernel_id"][str(kid)] += 1

    def close(self):
        if self.closed:
            return
        self.require_context()
        # Failed synchronization prevents unsafe unload; caller records the error.
        for handle in self.streams:
            self.check(self.cu.cuStreamSynchronize(C.c_void_p(handle)), "stream completion before close")
        errors = []
        for kid, (module, _, _, _) in list(self.modules.items()):
            rc = self.cu.cuModuleUnload(module)
            if rc:
                errors.append({"kernel_id": kid, "return_code": rc})
            else:
                del self.modules[kid]
        if errors:
            raise RuntimeError(f"Module unload failures: {errors}")
        self.closed = True


def make_softmax_function(torch_module, runtime):
    """First-order VJP only; no AMP, torch.compile, double backward, or causal mode."""
    t = torch_module

    class RattleSoftmax(t.autograd.Function):
        @staticmethod
        def forward(ctx, logits):
            if logits.ndim < 2 or logits.dtype != t.float32 or not logits.is_cuda:
                raise ValueError("Expected CUDA FP32 logits with at least two dimensions")
            dense = logits.contiguous()
            probability = t.empty_like(dense)
            runtime.launch("fwd", (dense.reshape(-1, dense.shape[-1]), probability.reshape(-1, dense.shape[-1])))
            ctx.save_for_backward(probability)
            return probability

        @staticmethod
        @t.autograd.function.once_differentiable
        def backward(ctx, upstream):
            probability, = ctx.saved_tensors
            gradient = upstream.contiguous()
            result = t.empty_like(probability)
            n = probability.shape[-1]
            runtime.launch("bwd", (probability.reshape(-1, n), gradient.reshape(-1, n), result.reshape(-1, n)))
            return result

    return RattleSoftmax.apply
