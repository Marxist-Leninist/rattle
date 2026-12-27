#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""CPU-only pinned artifact, host guard, ctypes ABI, and scoring tests.

Uses fake tensors and a mock CUDA Driver API with real ctypes callback
marshalling. This is neither PyTorch execution nor a GPU/driver proof.
"""
import argparse
import copy
import ctypes as C
import json
import math
import re
from pathlib import Path
from types import SimpleNamespace

from rattle_softmax_autograd import RattleSoftmaxRuntime, launch_geometry, verify_inputs
from train_attention_hybrid import PROTOCOL, aggregate, file_hash, timing_summary

P = C.c_void_p
SIGNATURES = {
    "cuCtxGetCurrent": [C.POINTER(P)], "cuCtxGetDevice": [C.POINTER(C.c_int)],
    "cuDeviceComputeCapability": [C.POINTER(C.c_int), C.POINTER(C.c_int), C.c_int],
    "cuModuleLoadData": [C.POINTER(P), P], "cuModuleGetFunction": [C.POINTER(P), P, C.c_char_p],
    "cuModuleUnload": [P], "cuFuncGetAttribute": [C.POINTER(C.c_int), C.c_int, P],
    "cuPointerGetAttribute": [P, C.c_int, C.c_uint64],
    "cuMemGetAddressRange_v2": [C.POINTER(C.c_uint64), C.POINTER(C.c_size_t), C.c_uint64],
    "cuLaunchKernel": [P, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint, P, C.POINTER(P), C.POINTER(P)],
    "cuStreamSynchronize": [P], "cuStreamGetCtx": [P, C.POINTER(P)],
    "cuFuncGetParamInfo": [P, C.c_size_t, C.POINTER(C.c_size_t), C.POINTER(C.c_size_t)],
}


def require(condition, message="check failed"):
    if not condition:
        raise AssertionError(message)


class FakeTensor:
    def __init__(self, address, rows, columns):
        self.address, self.shape = address, (rows, columns)
        self.dtype, self.is_cuda, self.device = "float32", True, SimpleNamespace(index=0)
        self.ndim, self.contiguous, self.recorded = 2, True, []
        self.capacity = rows * columns * 4

    def numel(self): return math.prod(self.shape)
    def element_size(self): return 4
    def data_ptr(self): return self.address
    def is_contiguous(self): return self.contiguous
    def untyped_storage(self):
        return SimpleNamespace(data_ptr=lambda: self.address, nbytes=lambda: self.capacity)
    def record_stream(self, stream): self.recorded.append(stream.cuda_stream)


STREAM = SimpleNamespace(cuda_stream=0x100000123, device=SimpleNamespace(index=0))
FAKE_TORCH = SimpleNamespace(Tensor=FakeTensor, float32="float32", cuda=SimpleNamespace(current_stream=lambda device: STREAM))


class MockFunction:
    def __init__(self, driver, name):
        self.driver, self.name, self.argtypes, self.restype = driver, name, None, None

    def __call__(self, *args):
        require(self.argtypes == SIGNATURES[self.name], "incorrect ctypes argument signature")
        require(self.restype is C.c_int, "incorrect ctypes result type")
        errors = []
        def callback(*converted):
            try:
                return self.driver.dispatch(self.name, converted)
            except BaseException as error:
                errors.append(error)
                return 9999
        thunk = C.CFUNCTYPE(C.c_int, *SIGNATURES[self.name])(callback)
        result = thunk(*args)
        if errors:
            raise errors[0]
        return result


class MockDriver:
    def __init__(self, images):
        self.images, self.context, self.sm, self.load_index = images, 0xcafe0001, 75, 0
        self.allocations, self.launches, self.calls, self.fail = {}, [], [], {}
        self.attribute_delta, self.parameter_delta, self.pointer_context_delta = 0, 0, 0
        for name in SIGNATURES:
            setattr(self, name, MockFunction(self, name))

    def dispatch(self, name, a):
        self.calls.append(name)
        if self.fail.get(name): return self.fail[name]
        if name == "cuCtxGetCurrent": a[0][0] = self.context
        elif name == "cuCtxGetDevice": a[0][0] = 0
        elif name == "cuDeviceComputeCapability": a[0][0], a[1][0] = divmod(self.sm, 10)
        elif name == "cuModuleLoadData":
            spec, data = self.images[self.load_index]
            require(C.string_at(a[1], len(data)) == data, "module bytes changed")
            a[0][0] = 0xa000 + self.load_index
            self.load_index += 1
        elif name == "cuModuleGetFunction":
            kid = a[1] - 0xa000
            require(a[2] == self.images[kid][0]["entry"].encode(), "wrong entry")
            a[0][0] = 0xf000 + kid
        elif name == "cuFuncGetAttribute":
            spec = self.images[a[2] - 0xf000][0]
            shared = re.search(r"(\d+) bytes smem", spec["ptxas_info"])
            attrs = {0: 1024, 1: int(shared.group(1)) if shared else 0, 3: 0,
                     4: int(re.search(r"Used (\d+) registers", spec["ptxas_info"]).group(1)) + self.attribute_delta, 6: 75}
            a[0][0] = attrs[a[1]]
        elif name == "cuFuncGetParamInfo":
            layouts = [(0,8),(8,8),(16,4),(20,4),(24,4)] if a[0] - 0xf000 < 6 else [(0,8),(8,8),(16,8),(24,4),(28,4)]
            offset, size = layouts[a[1]]
            a[2][0], a[3][0] = offset + self.parameter_delta, size
        elif name == "cuMemGetAddressRange_v2":
            a[0][0], a[1][0] = self.allocations[a[2]]
        elif name == "cuPointerGetAttribute":
            require(a[1] == 1)
            C.cast(a[0], C.POINTER(P))[0] = self.context + self.pointer_context_delta
        elif name == "cuStreamGetCtx":
            require(a[0] == STREAM.cuda_stream)
            a[1][0] = self.context
        elif name == "cuLaunchKernel":
            kid = a[0] - 0xf000
            widths = [8,8,4,4,4] if kid < 6 else [8,8,8,4,4]
            params = [C.cast(a[9][i], C.POINTER(C.c_uint64 if width == 8 else C.c_uint32))[0] for i, width in enumerate(widths)]
            self.launches.append({"kid": kid, "grid": a[1:4], "block": a[4:7], "shared": a[7], "stream": a[8], "params": params})
            require(not a[10], "extra launch buffer should be null")
        return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    images, provenance = verify_inputs(args.input_dir)
    rows = []
    def check(name, fn):
        try:
            fn()
            rows.append({"name": name, "passed": True})
        except BaseException as error:
            rows.append({"name": name, "passed": False, "error": str(error)})
    def rejects(fn):
        try:
            fn()
        except (ValueError, RuntimeError): return
        raise AssertionError("expected rejection")
    def fresh():
        driver = MockDriver(images)
        runtime = RattleSoftmaxRuntime(args.input_dir, FAKE_TORCH, driver=driver)
        return driver, runtime
    def tensors(driver, n, count=2, batch=17, offset=0):
        result = [FakeTensor(0x123450001000 + i * 0x1000000 + offset, batch, n) for i in range(count)]
        for tensor in result: driver.allocations[tensor.address] = (tensor.address, tensor.capacity)
        return result
    check("all_12_exact_cubin_hashes", lambda: require(len(images) == 12 and len(provenance["input_cubin_sha256"]) == 12))
    for n, regime in ((1,5),(31,5),(32,0),(33,5),(63,5),(64,1),(65,5),(128,1),(256,2),(512,3),(4096,4),(8192,5)):
        for direction in ("fwd", "bwd"):
            def marshalling(n=n, regime=regime, direction=direction):
                driver, runtime = fresh()
                ts = tensors(driver, n, 2 if direction == "fwd" else 3)
                runtime.launch(direction, ts)
                result = driver.launches[0]
                expected = [t.address for t in ts] + [17, n] + ([0] if direction == "fwd" else [])
                require(result["params"] == expected, "exact argument values/widths/order")
                require(result["kid"] == regime + (6 if direction == "bwd" else 0))
                require(result["grid"] == ((17 + (16,8,4,4,1,1)[regime] - 1) // (16,8,4,4,1,1)[regime], 1, 1))
                require(result["block"] == (images[result["kid"]][0]["block_x"],1,1))
                require(result["stream"] == STREAM.cuda_stream and result["shared"] == 0)
                require(all(t.recorded == [STREAM.cuda_stream] for t in ts))
                runtime.close()
                require(driver.calls.count("cuStreamSynchronize") == 1 and driver.calls.count("cuModuleUnload") == 12)
            check(f"ctypes_{direction}_N{n}", marshalling)
    for rows_value, n in ((-1,32),(True,32),(1,True),(1,0),(1,8193),(2**31,1),(2**30,128)):
        check(f"reject_shape_{rows_value}_{n}", lambda r=rows_value,n=n: rejects(lambda: launch_geometry(r,n,True)))
    for batch in (0,1,7,8,9,17):
        for n in (1,31,32,33,63,64,65):
            def coverage(batch=batch,n=n):
                regime, grid = launch_geometry(batch,n,True)
                rpc=(16,8,4,4,1,1)[regime]
                mapped=[cta*rpc+lane for cta in range(grid) for lane in range(rpc) if cta*rpc+lane<batch]
                require(mapped == list(range(batch)))
            check(f"host_geometry_coverage_B{batch}_N{n}", coverage)
    mutations = {
        "wrong_dtype": lambda d,r,t: setattr(t[0],"dtype","float64"),
        "wrong_device": lambda d,r,t: setattr(t[0].device,"index",1),
        "noncontiguous": lambda d,r,t: setattr(t[0],"contiguous",False),
        "output_overlap": lambda d,r,t: t.__setitem__(1,t[0]),
        "short_storage": lambda d,r,t: setattr(t[0],"capacity",4),
        "short_driver_span": lambda d,r,t: d.allocations.__setitem__(t[0].address,(t[0].address,4)),
        "pointer_context_drift": lambda d,r,t: setattr(d,"pointer_context_delta",1),
        "current_context_drift": lambda d,r,t: setattr(d,"context",d.context+1),
    }
    for name, mutate in mutations.items():
        def rejected(mutate=mutate):
            driver,runtime=fresh(); ts=tensors(driver,32); mutate(driver,runtime,ts)
            rejects(lambda: runtime.launch("fwd",ts)); require(not driver.launches)
        check(name,rejected)
    def unaligned():
        driver,runtime=fresh(); runtime.launch("fwd",tensors(driver,64,offset=4)); require(driver.launches[0]["kid"]==5);runtime.close()
    check("unaligned16_uses_scalar_fallback",unaligned)
    def zero_batch():
        driver,runtime=fresh(); runtime.launch("fwd",tensors(driver,32,batch=0)); require(not driver.launches);runtime.close()
    check("zero_batch_no_launch",zero_batch)
    for name in ("cuLaunchKernel","cuStreamSynchronize","cuModuleUnload"):
        def failure(name=name):
            driver,runtime=fresh(); ts=tensors(driver,32)
            if name=="cuLaunchKernel": driver.fail[name]=700; rejects(lambda:runtime.launch("fwd",ts));require(runtime.launch_counts["fwd"]==0)
            else:
                runtime.launch("fwd",ts);driver.fail[name]=700;rejects(runtime.close);require(not runtime.closed)
            driver.fail.clear();runtime.close()
        check(f"propagate_{name}_failure",failure)
    for field in ("attribute_delta","parameter_delta","sm"):
        def construction_failure(field=field):
            driver=MockDriver(images);setattr(driver,field,80 if field=="sm" else 1)
            rejects(lambda:RattleSoftmaxRuntime(args.input_dir,FAKE_TORCH,driver=driver));require(not driver.launches)
        check(f"reject_{field}",construction_failure)
    def index_formula():
        report={"softmax_stream_gate":{"passed":True},"runtime_closed":True,"errors":[],"runs":[]}
        for case in PROTOCOL["cases"]:
            for seed in PROTOCOL["seeds"]:report["runs"].append({"case":case,"seed":seed,"status":"passed","full_step_speed_ratio_diagnostic":2.0})
        score=aggregate(report);require(score["eligible"] and abs(score["hybrid_index"]-200)<1e-12 and score["ranking"][0]["arm"]=="hybrid")
        report["runs"][0]["status"]="failed";score=aggregate(report);require(not score["eligible"] and score["hybrid_index"] is None and not score["ranking"])
    check("combined_index_and_correctness_gate",index_formula)
    check("raw_median_mad",lambda:require(timing_summary([1.,2.,3.,4.,100.])["median_ms"]==3 and timing_summary([1.,2.,3.,4.,100.])["mad_ms"]==1))
    receipt={"schema":"rattle-hybrid-host-tests-v1","scope":"CPU-only mocks; no PyTorch, CUDA driver, GPU, or training execution",
             "passed":sum(row["passed"] for row in rows),"total":len(rows),"tests":rows,"provenance":provenance,
             "source_sha256":{name:file_hash(Path(__file__).with_name(name)) for name in ("rattle_softmax_autograd.py","train_attention_hybrid.py","test_host_adapter.py")}}
    args.receipt.write_text(json.dumps(receipt,indent=2)+"\n")
    print(json.dumps({"passed":receipt["passed"],"total":receipt["total"],"failures":[row for row in rows if not row["passed"]]},indent=2))
    return 0 if receipt["passed"]==receipt["total"] else 1


if __name__=="__main__":raise SystemExit(main())
