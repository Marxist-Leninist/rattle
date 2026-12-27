#!/usr/bin/env python3
"""Guarded experimental native FP32 batched GEMM on sm75.

The CUDA driver only loads and launches byte-identical Rattle-emitted images.
The output arithmetic is the image's sequential FP32 FFMA loop. There is no
PyTorch, cuBLAS, CPU arithmetic or alternate-kernel fallback.

Supported geometry: B=1..8, M/K/N=1..128, exact contiguous FP32 allocations,
no broadcasting or output aliasing. Inputs must be finite with absolute value
at most 16. validate_values() checks that precondition outside timed execution;
callers that change values must preserve or recheck it. Geometry is rechecked
on every launch. The strict proof covers scalar guards/index/grid/emission,
not a complete NVIDIA floating-point refinement theorem.
"""
from __future__ import annotations
import ctypes as C
import hashlib
import json
import math
from pathlib import Path

from baseline.rattle_batched_gemm import View, LayoutError, shape3, disjoint_outputs


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_prelaunch(directory):
    directory = Path(directory)
    report = json.loads((directory / 'prelaunch.json').read_text())
    if report.get('passed') is not True:
        raise LayoutError('Strict prelaunch admission has not passed')
    for name, expected in report['files'].items():
        path = directory / name
        if path.is_symlink() or digest(path) != expected:
            raise LayoutError('Changed admitted artifact: ' + name)
    required={'strict_build','emission_identity','cpu_contracts','ptx_symbolic_addresses','cubin_structure','pinned_runtime_sources'}
    if set(report['gates'])!=required or any(report['gates'][name] is not True for name in required):
        raise LayoutError('A prelaunch gate is false')
    return report


def geometry(a, b, out, ta=0, tb=0):
    if type(ta) is not int or type(tb) is not int or ta not in (0,1) or tb not in (0,1):
        raise LayoutError('Transpose flags must be integer zero or one')
    aa, bb, cc = map(shape3, (a.shape,b.shape,out.shape))
    batch, m, k = (aa[0],aa[2],aa[1]) if ta else aa
    batch_b, kb, n = (bb[0],bb[2],bb[1]) if tb else bb
    if batch != batch_b or k != kb or cc != (batch,m,n):
        raise LayoutError('Incompatible exact batched GEMM shapes')
    if not (1 <= batch <= 8 and all(1 <= v <= 128 for v in (m,k,n))):
        raise LayoutError('Outside admitted B1..8, M/K/N1..128 geometry')
    disjoint_outputs([out],[a,b])
    return batch,m,k,n


class NativeRuntime:
    def __init__(self, driver, directory=None, *, qualification=False):
        self.driver = driver
        self.directory = Path(directory or Path(__file__).parent)
        self.prelaunch = verify_prelaunch(self.directory)
        self.proof = C.CDLL(str(self.directory/'out/rattle_gemm_native_proved.so'))
        self.proof.rattle_gemm_admit.argtypes = [C.c_int64]*7
        self.proof.rattle_gemm_admit.restype = C.c_int64
        self.proof.rattle_gemm_grid.argtypes = [C.c_int64]*2
        self.proof.rattle_gemm_grid.restype = C.c_int64
        self.proof.rattle_gemm_index.argtypes = [C.c_int64]*6
        self.proof.rattle_gemm_index.restype = C.c_int64
        self.selected = None
        self.qualification = qualification
        if not qualification:
            selection = json.loads((self.directory/'selection.json').read_text())
            if selection.get('qualified') is not True or not selection.get('selected_threads'):
                raise LayoutError('No candidate passed the fixed qualification/selection gate')
            if selection['prelaunch_sha256'] != digest(self.directory/'prelaunch.json'):
                raise LayoutError('Selection belongs to different admitted artifacts')
            report_path=self.directory/'gpu_report.json'
            if selection['gpu_report_sha256'] != digest(report_path):
                raise LayoutError('Selection belongs to a different physical GPU report')
            from select_candidate import select,context_from_files
            protocol=json.loads((self.directory/'optimization_protocol.json').read_text())
            expected=select(json.loads(report_path.read_text()),protocol,context_from_files(self.directory))
            if any(selection.get(k)!=v for k,v in expected.items() if k!='gpu_report_sha256'):
                raise LayoutError('Selection does not reproduce the fixed qualification gate')
            self.selected = int(selection['selected_threads'])
        cu = driver.cu
        cu.cuDeviceComputeCapability.argtypes = [C.POINTER(C.c_int),C.POINTER(C.c_int),C.c_int]
        cu.cuDeviceComputeCapability.restype = C.c_int
        major,minor = C.c_int(),C.c_int()
        driver.check(cu.cuDeviceComputeCapability(C.byref(major),C.byref(minor),driver.device),'compute capability')
        if (major.value,minor.value) != (7,5):
            raise LayoutError('This experimental artifact supports sm75 only')
        self.kernels = {}
        meta = json.loads((self.directory/'out/rattle_gemm_emitted_meta.json').read_text())
        for record in meta['kernels']:
            threads = record['block_x']
            path = self.directory/'out/cubins'/record['cubin_file']
            raw = path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != record['cubin_sha256']:
                raise LayoutError('Changed emitted cubin')
            image = C.create_string_buffer(raw)
            module,fn = C.c_void_p(),C.c_void_p()
            driver.check(cu.cuModuleLoadData(C.byref(module),C.cast(image,C.c_void_p)),'native GEMM module load')
            driver.modules.append(module)
            driver.check(cu.cuModuleGetFunction(C.byref(fn),module,record['entry'].encode()),'native GEMM entry')
            self.kernels[threads] = fn
        if set(self.kernels) != {128,256}:
            raise LayoutError('Expected both fixed candidates')

    def plan(self,a,b,out,ta=0,tb=0,threads=None):
        chosen = self.selected if threads is None else threads
        if type(chosen) is not int or chosen not in self.kernels:
            raise LayoutError('A qualified or explicitly tested candidate is required')
        if not self.qualification and chosen != self.selected:
            raise LayoutError('This proposal was not selected by the fixed qualification gate')
        return Launch(self,a,b,out,ta,tb,chosen)


class Launch:
    def __init__(self,runtime,a,b,out,ta,tb,threads):
        self.runtime,self.driver = runtime,runtime.driver
        self.a,self.b,self.out,self.ta,self.tb,self.threads = a,b,out,ta,tb,threads
        self.dims = geometry(a,b,out,ta,tb)
        if any(v.buffer.driver is not self.driver for v in (a,b,out)):
            raise LayoutError('Foreign buffer/driver')
        self.signature = tuple((v.ptr,tuple(v.shape),v.buffer.size) for v in (a,b,out))
        batch,m,k,n = self.dims
        if runtime.proof.rattle_gemm_admit(batch,m,k,n,ta,tb,threads) != 1:
            raise LayoutError('Strict Rattle guard rejected candidate geometry')
        self.grid = int(runtime.proof.rattle_gemm_grid(batch*m*n,threads))
        if self.grid != (batch*m*n+threads-1)//threads:
            raise LayoutError('Proved grid disagrees with launch geometry')
        self.values = [C.c_uint64(a.ptr),C.c_uint64(b.ptr),C.c_uint64(out.ptr)] + [
            C.c_uint32(x) for x in (batch,m,k,n,ta,tb)]
        self.arguments = (C.c_void_p*9)(*[C.cast(C.byref(v),C.c_void_p) for v in self.values])

    def validate_values(self):
        import numpy as np
        for view in (self.a,self.b):
            x = view.buffer.read()
            if not np.isfinite(x).all() or np.max(np.abs(x)) > 16:
                raise LayoutError('Input violates finite abs<=16 precondition')

    def execute(self):
        if geometry(self.a,self.b,self.out,self.ta,self.tb) != self.dims:
            raise LayoutError('Changed plan geometry')
        now = tuple((v.ptr,tuple(v.shape),v.buffer.size) for v in (self.a,self.b,self.out))
        if now != self.signature or any(v.buffer.driver is not self.driver for v in (self.a,self.b,self.out)):
            raise LayoutError('Changed allocation after plan capture')
        if self.runtime.proof.rattle_gemm_admit(*self.dims,self.ta,self.tb,self.threads) != 1:
            raise LayoutError('Strict launch guard rejected plan')
        self.driver.check(self.driver.cu.cuLaunchKernel(
            self.runtime.kernels[self.threads],self.grid,1,1,self.threads,1,1,0,
            self.driver.stream,self.arguments,None),'native GEMM launch')
        name='native_gemm_'+str(self.threads)
        self.driver.calls[name]=self.driver.calls.get(name,0)+1


def get_runtime(driver,runtime):
    if runtime is not None:
        if runtime.driver is not driver:
            raise LayoutError('Foreign native runtime')
        return runtime
    current=getattr(driver,'rattle_native_gemm',None)
    if current is None:
        current=NativeRuntime(driver)
        driver.rattle_native_gemm=current
    return current


class GemmPlan:
    """Drop-in bounded forward plan; Buffer/copies parameters preserve peer ABI."""
    def __init__(self,driver,Buffer,a,b,out,copies=None,*,runtime=None,threads=None):
        self.driver,self.a,self.b,self.out=driver,a,b,out
        self.runtime=get_runtime(driver,runtime)
        self.launch=self.runtime.plan(a,b,out,0,0,threads)
        self.scratch_bytes=0

    def execute(self):
        self.launch.execute()

    def validate_values(self):
        self.launch.validate_values()


class GemmBackwardPlan:
    """dA=dC@B.T and dB=A.T@dC, two native launches, zero packing."""
    def __init__(self,driver,Buffer,a,b,dc,da,db,*,runtime=None,threads=None):
        geometry(a,b,dc)
        if tuple(da.shape)!=tuple(a.shape) or tuple(db.shape)!=tuple(b.shape):
            raise LayoutError('Gradient output shape mismatch')
        disjoint_outputs([da,db],[a,b,dc])
        self.driver,self.a,self.b,self.dc,self.da,self.db=driver,a,b,dc,da,db
        self.runtime=get_runtime(driver,runtime)
        self.left=self.runtime.plan(dc,b,da,0,1,threads)
        self.right=self.runtime.plan(a,dc,db,1,0,threads)
        self.scratch_bytes=0

    def execute(self):
        disjoint_outputs([self.da,self.db],[self.a,self.b,self.dc])
        self.left.execute();self.right.execute()

    def validate_values(self):
        self.left.validate_values();self.right.validate_values()
