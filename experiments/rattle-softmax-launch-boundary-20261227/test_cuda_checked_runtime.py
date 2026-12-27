#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Mock CUDA Driver API tests, including real ctypes callback marshalling.

There are no CUDA/GPU calls. Optional --library/--receipt select the qualified
CPU Rattle contracts. Without them, an explicitly test-only integer fixture is
used to isolate wrapper/driver composition; that mode is not Rattle execution.
No mock-driver result is a proof of the CUDA driver or GPU hardware.
"""
from __future__ import annotations

import argparse
from collections import Counter
import ctypes as C
from dataclasses import replace
import gc
import hashlib
import json
from pathlib import Path
import time
import weakref

import checked_launch as cl
import cuda_checked_runtime as rt
from test_launch_plans import CountedNative, Suite, require


BASE = Path(__file__).resolve().parent
P = C.c_void_p
SIGNATURES = {
    "cuCtxGetCurrent": [C.POINTER(P)],
    "cuCtxGetDevice": [C.POINTER(C.c_int)],
    "cuDeviceComputeCapability": [C.POINTER(C.c_int), C.POINTER(C.c_int), C.c_int],
    "cuModuleLoadData": [C.POINTER(P), P],
    "cuModuleGetFunction": [C.POINTER(P), P, C.c_char_p],
    "cuModuleUnload": [P],
    "cuFuncGetAttribute": [C.POINTER(C.c_int), C.c_int, P],
    "cuPointerGetAttribute": [P, C.c_int, C.c_uint64],
    "cuMemGetAddressRange_v2": [C.POINTER(C.c_uint64), C.POINTER(C.c_size_t), C.c_uint64],
    "cuLaunchKernel": [P, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint,
                       C.c_uint, P, C.POINTER(P), C.POINTER(P)],
    "cuStreamSynchronize": [P],
    "cuFuncGetParamInfo": [P, C.c_size_t, C.POINTER(C.c_size_t), C.POINTER(C.c_size_t)],
}


def expect(error_type, operation):
    try:
        operation()
    except error_type as exc:
        return exc
    raise AssertionError(f"expected {error_type.__name__}")


class TEST_ONLY_IntegerFixture:
    """Unproved arbitrary-precision host arithmetic for mock-driver isolation."""
    def call(self, name, *a):
        for value in a:
            cl.integer(value, "test integer", -(1 << 63), cl.I64_MAX)
        if name == "checked_elements":
            b, n = a
            return b * n if 0 <= b <= (1 << 31) - 1 and 1 <= n <= 4096 and b*n <= cl.U32_MAX else -1
        if name == "checked_grid":
            b, r = a
            return (b + r - 1) // r if 0 <= b <= (1 << 31) - 1 and r in (1, 8) else -1
        if name == "checked_span_end":
            base, capacity, needed, alignment = a
            valid = (base >= 0 and capacity >= 0 and needed >= 0 and capacity >= needed
                     and base + capacity <= cl.I64_MAX and alignment in (4, 16)
                     and base % alignment == 0)
            return base + needed if valid else -1
        if name == "disjoint_spans":
            x, nx, y, ny = a
            if min(a) < 0 or x + nx > cl.I64_MAX or y + ny > cl.I64_MAX:
                return -1
            return int(nx == 0 or ny == 0 or x + nx <= y or y + ny <= x)
        if name == "vector4_eligible":
            n, base = a
            return int(n % 4 == 0 and base % 16 == 0) if 1 <= n <= 4096 and base >= 0 else -1
        raise AssertionError(f"unexpected test-fixture export: {name}")


class MockFunction:
    """A mock API callable that really traverses a ctypes C callback boundary."""
    def __init__(self, driver, name):
        self.driver, self.name = driver, name
        self.argtypes, self.restype = None, None

    def __call__(self, *args):
        require(self.argtypes == SIGNATURES[self.name], f"wrong ctypes signature: {self.name}")
        require(self.restype is C.c_int, f"wrong ctypes return type: {self.name}")
        errors = []

        def callback(*converted):
            try:
                return self.driver.dispatch(self.name, converted)
            except Exception as exc:
                errors.append(exc)
                return 9999

        thunk = C.CFUNCTYPE(C.c_int, *SIGNATURES[self.name])(callback)
        result = thunk(*args)
        if errors:
            raise errors[0]
        return result


class MockDriver:
    def __init__(self, image, *, parameter_info=True):
        self.image = image
        self.context, self.device, self.sm = 0xCA110000, 0, image.spec.sm
        self.module, self.function = 0xA1010000, 0xF1010000
        self.attrs = {0: 1024, 1: image.spec.static_shared_bytes, 3: 0,
                      4: image.spec.registers, 6: image.spec.sm}
        self.parameter_info = list(zip(image.spec.parameter_offsets, image.spec.parameter_sizes))
        self.allocations, self.pointer_contexts = {}, {}
        self.errors, self.calls, self.events, self.launches = {}, Counter(), [], []
        self.loaded_bytes = None
        for name in SIGNATURES:
            if name != "cuFuncGetParamInfo" or parameter_info:
                setattr(self, name, MockFunction(self, name))

    def register(self, buffers):
        for buf in buffers:
            self.allocations[buf.address] = (buf.address, buf.capacity_bytes)
            self.pointer_contexts[buf.address] = self.context

    def dispatch(self, name, a):
        self.calls[name] += 1
        self.events.append(name)
        if self.errors.get(name, 0):
            return self.errors[name]
        if name == "cuCtxGetCurrent":
            a[0][0] = self.context
        elif name == "cuCtxGetDevice":
            a[0][0] = self.device
        elif name == "cuDeviceComputeCapability":
            require(a[2] == self.device, "wrong CUDA device")
            a[0][0], a[1][0] = divmod(self.sm, 10)
        elif name == "cuModuleLoadData":
            self.loaded_bytes = C.string_at(a[1], self.image.spec.cubin_bytes)
            require(self.loaded_bytes == self.image.data, "module bytes changed in ctypes marshalling")
            a[0][0] = self.module
        elif name == "cuModuleGetFunction":
            require(a[1] == self.module, "wrong module handle")
            require(a[2] == self.image.spec.entry.encode(), "wrong kernel symbol")
            a[0][0] = self.function
        elif name == "cuFuncGetAttribute":
            require(a[2] == self.function, "wrong attribute function handle")
            a[0][0] = self.attrs[a[1]]
        elif name == "cuFuncGetParamInfo":
            require(a[0] == self.function, "wrong parameter function handle")
            offset, size = self.parameter_info[a[1]]
            a[2][0], a[3][0] = offset, size
        elif name == "cuMemGetAddressRange_v2":
            base, size = self.allocations[a[2]]
            a[0][0], a[1][0] = base, size
        elif name == "cuPointerGetAttribute":
            require(a[1] == 1, "wrong pointer attribute selector")
            C.cast(a[0], C.POINTER(P))[0] = self.pointer_contexts[a[2]]
        elif name == "cuLaunchKernel":
            require(a[0] == self.function, "wrong launch function handle")
            require(not bool(a[10]), "extra parameter buffer must be null")
            params, raw_params = [], []
            for i, width in enumerate(self.image.spec.parameter_sizes):
                require(bool(a[9][i]), "null kernel argument pointer")
                kind = C.c_uint64 if width == 8 else C.c_uint32
                params.append(C.cast(a[9][i], C.POINTER(kind))[0])
                raw_params.append(C.string_at(a[9][i], width).hex())
            self.launches.append({"grid": a[1:4], "block": a[4:7], "shared": a[7],
                                  "stream": a[8], "parameters": params, "parameter_bytes": raw_params})
        elif name == "cuStreamSynchronize":
            pass
        elif name == "cuModuleUnload":
            require(a[0] == self.module, "wrong unload module handle")
        else:
            raise AssertionError(f"unimplemented mock CUDA function {name}")
        return 0


class Owner:
    pass


def make_buffers(image, rows=9, columns=33):
    needed = rows * columns * 4
    count = 2 if image.spec.direction == "forward" else 3
    return tuple(cl.Buffer(0x123450001000 + i * 0x100000, needed, Owner()) for i in range(count))


def exercise(suite, native, images, drivers):
    fwd, bwd = images["v1-fwd"], images["v1-bwd"]

    def new(image=fwd, **kwargs):
        driver = MockDriver(image, **kwargs)
        drivers.append(driver)
        return driver

    def prepared(image=fwd, *, rows=9, columns=33, causal=0, stream=0x100000123):
        driver = new(image)
        kernel = rt.CheckedCudaKernel(image, native, driver=driver)
        buffers = make_buffers(image, rows, columns)
        driver.register(buffers)
        launch = kernel.prepare(rows, columns, buffers, causal=causal, stream=stream)
        return driver, kernel, launch, buffers

    def exact_marshalling(image):
        driver, kernel, launch, buffers = prepared(image, causal=int(image.spec.direction == "forward"))
        launch.launch()
        require(len(driver.launches) == 1, "launch was omitted or duplicated")
        observed = driver.launches[0]
        expected_params = [b.address for b in buffers] + [9, 33]
        if image.spec.direction == "forward":
            expected_params.append(1)
        require(observed["parameters"] == expected_params, "parameter value/order/width mismatch")
        expected_bytes = [value.to_bytes(width, "little").hex()
                          for value, width in zip(expected_params, image.spec.parameter_sizes)]
        require(observed["parameter_bytes"] == expected_bytes, "raw parameter packing mismatch")
        require(observed["grid"] == (9, 1, 1) and observed["block"] == (256, 1, 1), "launch geometry changed")
        require(observed["shared"] == 0 and observed["stream"] == 0x100000123, "stream truncation or wrong shared memory")
        require(driver.calls["cuStreamSynchronize"] == 1 and not launch.pending, "synchronous completion not observed")
        require(kernel.parameter_layout_checked, "parameter API checks were skipped")
        kernel.close()
        require(driver.calls["cuModuleUnload"] == 1 and launch.closed and kernel.closed, "close did not release wrapper state")

    for name, image in (("forward", fwd), ("backward", bwd)):
        suite.case(f"{name}_exact_ctypes_marshalling", "acceptance", "marshalling",
                   lambda image=image: exact_marshalling(image))
        for index in range(len(image.spec.parameter_sizes)):
            for part in (0, 1):
                def bad_parameter(image=image, index=index, part=part):
                    driver = new(image)
                    pair = list(driver.parameter_info[index])
                    pair[part] += 4
                    driver.parameter_info[index] = tuple(pair)
                    expect(cl.LaunchRejected, lambda: rt.CheckedCudaKernel(image, native, driver=driver))
                    require(driver.calls["cuLaunchKernel"] == 0 and driver.calls["cuModuleUnload"] == 1,
                            "bad ABI launched or leaked the module without cleanup")
                suite.case(f"{name}_param_{index}_component_{part}", "rejection", "parameter_abi", bad_parameter)

    for label, selector, value in (("max_threads", 0, 255), ("static_shared", 1, fwd.spec.static_shared_bytes + 4),
                                    ("local_memory", 3, 4), ("registers", 4, fwd.spec.registers + 1), ("binary_sm", 6, 80)):
        def attr_bad(selector=selector, value=value):
            driver = new()
            driver.attrs[selector] = value
            expect(cl.LaunchRejected, lambda: rt.CheckedCudaKernel(fwd, native, driver=driver))
            require(driver.calls["cuLaunchKernel"] == 0 and driver.calls["cuModuleUnload"] == 1,
                    "metadata mismatch did not clean up without launch")
        suite.case(f"attribute_{label}", "rejection", "attributes", attr_bad)

    for label in ("no_context", "wrong_architecture"):
        def before_load(label=label):
            driver = new()
            if label == "no_context":
                driver.context = 0
            else:
                driver.sm = 80
            expect(cl.LaunchRejected, lambda: rt.CheckedCudaKernel(fwd, native, driver=driver))
            require(driver.calls["cuModuleLoadData"] == 0 and driver.calls["cuLaunchKernel"] == 0,
                    "invalid initial device state loaded or launched")
        suite.case(label, "rejection", "context", before_load)

    for api in ("cuModuleLoadData", "cuModuleGetFunction", "cuFuncGetAttribute", "cuFuncGetParamInfo"):
        def init_error(api=api):
            driver = new()
            driver.errors[api] = 700
            expect(rt.CudaError, lambda: rt.CheckedCudaKernel(fwd, native, driver=driver))
            require(driver.calls["cuLaunchKernel"] == 0, "initialization error permitted launch")
            require(driver.calls["cuModuleUnload"] == int(api != "cuModuleLoadData"), "wrong failed-init cleanup count")
        suite.case(f"initialization_error_{api}", "rejection", "api_errors", init_error)

    def cleanup_secondary_failure():
        driver = new()
        driver.attrs[4] += 1
        driver.errors["cuModuleUnload"] = 700
        error = expect(rt.CudaError, lambda: rt.CheckedCudaKernel(fwd, native, driver=driver))
        require(isinstance(error.__cause__, cl.LaunchRejected), "primary validation failure was lost")
        require("700" in str(error), "secondary unload failure was not reported")
        require(hasattr(error, "kernel") and not error.kernel.closed,
                "failed cleanup did not preserve the kernel for retry")
        require(driver.calls["cuLaunchKernel"] == 0, "rejected kernel launched")
        driver.errors.clear()
        error.kernel.close()
        require(error.kernel.closed and driver.calls["cuModuleUnload"] == 2,
                "failed initialization cleanup could not be retried")
    suite.case("initialization_cleanup_secondary_failure", "rejection", "api_errors", cleanup_secondary_failure)

    def old_driver():
        driver = new(parameter_info=False)
        kernel = rt.CheckedCudaKernel(fwd, native, driver=driver)
        require(not kernel.parameter_layout_checked, "missing API incorrectly reported checked")
        kernel.close()
    suite.case("optional_parameter_api_unavailable", "acceptance", "parameter_abi", old_driver)

    for label, kwargs in (("negative_rows", {"rows": -1}), ("zero_columns", {"columns": 0}),
                          ("wrong_grid", {"grid_x": 8}), ("wrong_block", {"block": (128, 1, 1)}),
                          ("invalid_causal", {"causal": -1}), ("invalid_stream", {"stream": -1})):
        def invalid_plan(kwargs=kwargs):
            driver = new()
            kernel = rt.CheckedCudaKernel(fwd, native, driver=driver)
            buffers = make_buffers(fwd)
            driver.register(buffers)
            args = {"rows": 9, "columns": 33, "buffers": buffers}
            args.update(kwargs)
            expect(cl.LaunchRejected, lambda: kernel.prepare(**args))
            require(driver.calls["cuLaunchKernel"] == 0, "invalid plan reached launch")
            kernel.close()
        suite.case(f"invalid_plan_{label}", "rejection", "plans", invalid_plan)

    for label in ("missing_owner", "short_driver_span", "driver_base_after_pointer", "wrong_pointer_context",
                  "allocation_query_error", "pointer_query_error"):
        def memory_case(label=label):
            driver = new()
            kernel = rt.CheckedCudaKernel(fwd, native, driver=driver)
            buffers = make_buffers(fwd)
            driver.register(buffers)
            error = cl.LaunchRejected
            if label == "missing_owner":
                buffers = (replace(buffers[0], owner=None), buffers[1])
            elif label == "short_driver_span":
                driver.allocations[buffers[0].address] = (buffers[0].address, buffers[0].capacity_bytes - 1)
            elif label == "driver_base_after_pointer":
                driver.allocations[buffers[0].address] = (buffers[0].address + 4, buffers[0].capacity_bytes)
            elif label == "wrong_pointer_context":
                driver.pointer_contexts[buffers[0].address] += 16
            else:
                api = "cuMemGetAddressRange_v2" if label == "allocation_query_error" else "cuPointerGetAttribute"
                driver.errors[api] = 700
                error = rt.CudaError
            expect(error, lambda: kernel.prepare(9, 33, buffers))
            require(not kernel.prepared and driver.calls["cuLaunchKernel"] == 0, "invalid memory produced a prepared launch")
            kernel.close()
        suite.case(label, "rejection", "memory", memory_case)

    def interior_pointer():
        driver = new()
        kernel = rt.CheckedCudaKernel(fwd, native, driver=driver)
        buffers = make_buffers(fwd)
        driver.register(buffers)
        for b in buffers:
            driver.allocations[b.address] = (b.address - 64, b.capacity_bytes + 128)
        launch = kernel.prepare(9, 33, buffers)
        launch.launch()
        kernel.close()
    suite.case("valid_interior_allocation_spans", "acceptance", "memory", interior_pointer)

    for phase in ("prepare", "launch", "synchronize", "close"):
        def drift(phase=phase):
            driver, kernel, launch, buffers = prepared()
            if phase in ("synchronize", "close"):
                launch.launch(synchronize=False)
            saved = driver.context
            launches = driver.calls["cuLaunchKernel"]
            driver.context += 16
            action = {"prepare": lambda: kernel.prepare(9, 33, buffers), "launch": launch.launch,
                      "synchronize": launch.synchronize, "close": kernel.close}[phase]
            expect(cl.LaunchRejected, action)
            require(driver.calls["cuLaunchKernel"] == launches, "context drift permitted a launch")
            if phase in ("synchronize", "close"):
                require(launch.pending and not launch.closed and not kernel.closed, "context drift lost pending state")
            driver.context = saved
            kernel.close()
        suite.case(f"context_drift_{phase}", "rejection", "context", drift)

    def ownership():
        driver, kernel, launch, buffers = prepared()
        owner_refs = [weakref.ref(b.owner) for b in buffers]
        launch.launch(synchronize=False)
        del buffers, launch
        gc.collect()
        require(all(ref() is not None for ref in owner_refs), "pending launch lost allocation owner")
        kernel.close()
        gc.collect()
        require(all(ref() is None for ref in owner_refs), "completed unreferenced plans retain allocation owners")
    suite.case("allocation_owner_lifetime", "acceptance", "ownership", ownership)

    def async_close():
        driver, kernel, launch, _ = prepared()
        launch.launch(synchronize=False)
        require(launch.pending and driver.calls["cuStreamSynchronize"] == 0, "async launch synchronized early")
        kernel.close()
        require(driver.events[-2:] == ["cuStreamSynchronize", "cuModuleUnload"], "unload preceded completion")
        require(launch.closed and kernel.closed, "successful close did not close state")
        count = dict(driver.calls)
        kernel.close()
        launch.close()
        require(dict(driver.calls) == count, "repeated close made additional driver calls")
        expect(cl.LaunchRejected, launch.launch)
    suite.case("async_close_order_and_idempotence", "acceptance", "lifecycle", async_close)

    def repeated_sync():
        driver, kernel, launch, _ = prepared()
        launch.launch(synchronize=False)
        launch.synchronize()
        launch.synchronize()
        require(driver.calls["cuStreamSynchronize"] == 1 and not launch.pending, "sync was duplicated")
        kernel.close()
    suite.case("synchronize_idempotence", "acceptance", "lifecycle", repeated_sync)

    for action_name in ("synchronize", "prepared_close", "kernel_close"):
        def sync_failure(action_name=action_name):
            driver, kernel, launch, _ = prepared()
            launch.launch(synchronize=False)
            driver.errors["cuStreamSynchronize"] = 700
            action = {"synchronize": launch.synchronize, "prepared_close": launch.close, "kernel_close": kernel.close}[action_name]
            expect(rt.CudaError, action)
            require(launch.pending and not launch.closed and not kernel.closed, "failed completion lost state")
            require(driver.calls["cuModuleUnload"] == 0, "module unloaded after failed synchronization")
            driver.errors.clear()
            kernel.close()
        suite.case(f"async_failure_{action_name}", "rejection", "api_errors", sync_failure)

    def unload_failure():
        driver, kernel, launch, _ = prepared()
        driver.errors["cuModuleUnload"] = 700
        expect(rt.CudaError, kernel.close)
        require(not kernel.closed and launch.closed, "failed unload marked module closed or retained plan")
        driver.errors.clear()
        kernel.close()
        require(kernel.closed and driver.calls["cuModuleUnload"] == 2, "unload retry did not occur")
    suite.case("module_unload_failure_propagates", "rejection", "api_errors", unload_failure)

    def launch_failure():
        driver, kernel, launch, _ = prepared()
        driver.errors["cuLaunchKernel"] = 700
        expect(rt.CudaError, launch.launch)
        require(not launch.pending and driver.calls["cuStreamSynchronize"] == 0, "failed submission marked pending")
        driver.errors.clear()
        kernel.close()
    suite.case("launch_error_propagates", "rejection", "api_errors", launch_failure)

    def zero_batch():
        driver = new()
        kernel = rt.CheckedCudaKernel(fwd, native, driver=driver)
        launch = kernel.prepare(0, 33, ())
        launch.launch()
        launch.synchronize()
        require(driver.calls["cuLaunchKernel"] == 0 and driver.calls["cuStreamSynchronize"] == 0,
                "empty batch touched CUDA launch/completion")
        kernel.close()
    suite.case("empty_batch_no_launch", "acceptance", "plans", zero_batch)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path)
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--fixtures-dir", type=Path, required=True)
    parser.add_argument("--registry", type=Path, default=BASE / "kernel_registry.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if bool(args.library) != bool(args.receipt):
        parser.error("--library and --receipt must be supplied together")
    started = time.time()
    suite, drivers = Suite(), []
    native, report = None, {"schema": "rattle.softmax.mock-driver-tests.v1",
        "started_at_unix": started, "real_cuda_calls": 0, "gpu_execution": False,
        "actual_rattle_library_used": False,
        "integer_contract_mode": "qualified_native_library" if args.library else "TEST_ONLY_unproved_integer_fixture",
        "boundaries": ["All CUDA API responses are mock data.",
                       "ctypes callbacks test the declared ABI and byte marshalling, not the NVIDIA implementation.",
                       "No numerical GPU execution or whole-driver/hardware proof is claimed."]}
    try:
        registry_raw = args.registry.read_bytes()
        specs = cl.load_registry(args.registry, cl.digest(registry_raw))
        images = {key: cl.BoundImage.verify(specs[key], (args.fixtures_dir / filename).read_bytes())
                  for key, filename in (("v1-fwd", "fwd.cubin"), ("v1-bwd", "bwd.cubin"))}
        source = cl.NativeContracts(args.library, args.receipt) if args.library else TEST_ONLY_IntegerFixture()
        native = CountedNative(source)
        report["actual_rattle_library_used"] = bool(args.library)
        report["inputs"] = {"registry_sha256": cl.digest(registry_raw),
                            "runtime_sha256": hashlib.sha256(Path(rt.__file__).read_bytes()).hexdigest(),
                            "test_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                            "fixture_hashes": {key: cl.digest(image.data) for key, image in images.items()}}
        if args.library:
            report["inputs"].update(library_sha256=hashlib.sha256(args.library.read_bytes()).hexdigest(),
                                     build_receipt_sha256=hashlib.sha256(args.receipt.read_bytes()).hexdigest())
        exercise(suite, native, images, drivers)
    except Exception as exc:
        report["setup_or_runner_error"] = {"type": type(exc).__name__, "message": str(exc)}
    report["cases"] = suite.cases
    report["total"] = len(suite.cases)
    report["passed"] = sum(c["status"] == "passed" for c in suite.cases)
    report["failed"] = sum(c["status"] == "failed" for c in suite.cases)
    report["integer_calls_by_export"] = dict(native.calls) if native else {}
    report["integer_calls_total"] = sum(report["integer_calls_by_export"].values())
    report["mock_driver_calls"] = dict(sum((driver.calls for driver in drivers), Counter()))
    report["mock_driver_calls_total"] = sum(report["mock_driver_calls"].values())
    report["actual_native_rattle_calls"] = report["integer_calls_total"] if args.library else 0
    report["status"] = "passed" if suite.cases and not report["failed"] and "setup_or_runner_error" not in report else "failed"
    report["finished_at_unix"], report["elapsed_s"] = time.time(), round(time.time() - started, 6)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: report[key] for key in ("status", "total", "passed", "failed", "actual_native_rattle_calls", "mock_driver_calls_total")}))
    for case in suite.cases:
        if case["status"] == "failed":
            print(json.dumps(case))
    if "setup_or_runner_error" in report:
        print(json.dumps(report["setup_or_runner_error"]))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
