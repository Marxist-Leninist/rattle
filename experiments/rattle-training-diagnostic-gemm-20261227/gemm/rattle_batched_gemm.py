#!/usr/bin/env python3
"""Batched FP32 GEMM and its two input gradients from pinned Rattle matvec.

All arithmetic is mode12 (bounded FP32 matvec) and mode0 (FP32 vector sum).
CUDA device-to-device copies provide packing/transposition. No numerical host,
PyTorch, cuBLAS or alternate-kernel fallback is present. This Python composition
is empirically checked; it does not extend the emitter's formal proof scope.
"""
from __future__ import annotations
import ctypes as C
import math
from dataclasses import dataclass

K_TILE = 1024
ROW_TILE = 128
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


def tiles(length, maximum):
    if type(length) is not int or type(maximum) is not int or min(length, maximum) <= 0:
        raise LayoutError("Invalid tile extent")
    return [(start, min(maximum, length-start)) for start in range(0, length, maximum)]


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
    for view in list(outputs)+list(inputs): view.validate()
    for i, out in enumerate(outputs):
        for other in list(inputs)+list(outputs[i+1:]):
            if max(out.ptr, other.ptr) < min(out.ptr+out.elements*4, other.ptr+other.elements*4):
                raise LayoutError("Output aliases an input or another output")


class CUDA_MEMCPY2D(C.Structure):
    _fields_ = [
        ("srcXInBytes", C.c_size_t), ("srcY", C.c_size_t),
        ("srcMemoryType", C.c_int), ("srcHost", C.c_void_p),
        ("srcDevice", C.c_uint64), ("srcArray", C.c_void_p), ("srcPitch", C.c_size_t),
        ("dstXInBytes", C.c_size_t), ("dstY", C.c_size_t),
        ("dstMemoryType", C.c_int), ("dstHost", C.c_void_p),
        ("dstDevice", C.c_uint64), ("dstArray", C.c_void_p), ("dstPitch", C.c_size_t),
        ("WidthInBytes", C.c_size_t), ("Height", C.c_size_t),
    ]


class DeviceCopies:
    def __init__(self, driver):
        self.driver = driver
        self.calls = 0
        self.copied_payload_bytes = 0
        driver.cu.cuMemcpy2DAsync_v2.argtypes = [C.POINTER(CUDA_MEMCPY2D), C.c_void_p]
        driver.cu.cuMemcpy2DAsync_v2.restype = C.c_int
        driver.cu.cuDeviceComputeCapability.argtypes = [C.POINTER(C.c_int), C.POINTER(C.c_int), C.c_int]
        driver.cu.cuDeviceComputeCapability.restype = C.c_int
        major,minor = C.c_int(),C.c_int()
        driver.check(driver.cu.cuDeviceComputeCapability(C.byref(major),C.byref(minor),driver.device),"compute capability")
        if (major.value,minor.value)!=(7,5):
            raise LayoutError("Pinned numerical kernels support sm75 only")

    def rect(self, dst, dst_pitch, src, src_pitch, width, height, dst_capacity, src_capacity):
        # Capacities are from the supplied pointer to the end of its allocation.
        values=(dst,dst_pitch,src,src_pitch,width,height,dst_capacity,src_capacity)
        if any(type(v) is not int or v <= 0 for v in values):
            raise LayoutError("Invalid rectangular copy")
        if any(v % 4 for v in (dst,src,dst_pitch,src_pitch,width)):
            raise LayoutError("FP32 copy alignment required")
        if width>min(dst_pitch,src_pitch): raise LayoutError("Copy width exceeds pitch")
        if (height-1)*dst_pitch+width>dst_capacity or (height-1)*src_pitch+width>src_capacity:
            raise LayoutError("Rectangular copy exceeds declared allocation")
        d=CUDA_MEMCPY2D()
        d.srcMemoryType=d.dstMemoryType=2
        d.srcDevice=src;d.dstDevice=dst;d.srcPitch=src_pitch;d.dstPitch=dst_pitch
        d.WidthInBytes=width;d.Height=height
        self.driver.check(self.driver.cu.cuMemcpy2DAsync_v2(C.byref(d),self.driver.stream),"device packing copy")
        self.calls+=1;self.copied_payload_bytes+=width*height

    def transpose(self, src, dst):
        src.validate();dst.validate()
        if dst.shape!=(src.shape[0],src.shape[2],src.shape[1]):raise LayoutError("Transpose shape mismatch")
        disjoint_outputs([dst],[src])
        batches,rows,columns=src.shape
        for batch in range(batches):
            for column in range(columns):
                so=(batch*rows*columns+column)*4
                do=(batch*rows*columns+column*rows)*4
                self.rect(dst.ptr+do,4,src.ptr+so,columns*4,4,rows,
                          dst.elements*4-do,src.elements*4-so)


class GemmPlan:
    def __init__(self,driver,Buffer,a,b,out,copies=None):
        self.driver,self.a,self.b,self.out=driver,a,b,out
        self.batch,self.m,self.k,self.n=compatible(a.shape,b.shape,out.shape)
        disjoint_outputs([out],[a,b])
        if any(x.buffer.driver is not driver for x in (a,b,out)):raise LayoutError("Foreign buffer/driver")
        self.copies=copies or DeviceCopies(driver)
        self.rows=tiles(self.m,ROW_TILE);self.inner=tiles(self.k,K_TILE)
        r=min(self.m,ROW_TILE);k=min(self.k,K_TILE)
        self.matrix=Buffer(driver,(r*k,));self.vector=Buffer(driver,(k,))
        self.partial=Buffer(driver,(r,));self.accumulators=[Buffer(driver,(r,)),Buffer(driver,(r,))]
        self.scratch_bytes=4*(r*k+k+3*r)

    def execute(self):
        # Recheck views before every execution; no automatic conversion/fallback.
        compatible(self.a.shape,self.b.shape,self.out.shape)
        disjoint_outputs([self.out],[self.a,self.b])
        d,cp=self.driver,self.copies
        for batch in range(self.batch):
            for row,rows in self.rows:
                for column in range(self.n):
                    current=0
                    for part,(inner,width) in enumerate(self.inner):
                        ao=((batch*self.m+row)*self.k+inner)*4
                        bo=((batch*self.k+inner)*self.n+column)*4
                        cp.rect(self.matrix.ptr,width*4,self.a.ptr+ao,self.k*4,width*4,rows,
                                self.matrix.size*4,self.a.elements*4-ao)
                        cp.rect(self.vector.ptr,4,self.b.ptr+bo,self.n*4,4,width,
                                self.vector.size*4,self.b.elements*4-bo)
                        d.run(12,self.partial.ptr,self.matrix.ptr,self.vector.ptr,width,0.0,rows)
                        if part==0:
                            cp.rect(self.accumulators[current].ptr,rows*4,self.partial.ptr,rows*4,rows*4,1,
                                    self.accumulators[current].size*4,self.partial.size*4)
                        else:
                            other=1-current
                            d.run(0,self.accumulators[other].ptr,self.accumulators[current].ptr,self.partial.ptr,1.0,1.0,rows)
                            current=other
                    oo=((batch*self.m+row)*self.n+column)*4
                    cp.rect(self.out.ptr+oo,self.n*4,self.accumulators[current].ptr,4,4,rows,
                            self.out.elements*4-oo,self.accumulators[current].size*4)


class GemmBackwardPlan:
    """For C=A@B, compute dA=dC@B^T and dB=A^T@dC on the device."""
    def __init__(self,driver,Buffer,a,b,dc,da,db):
        batch,m,k,n=compatible(a.shape,b.shape,dc.shape)
        if da.shape!=a.shape or db.shape!=b.shape:raise LayoutError("Gradient output shape mismatch")
        disjoint_outputs([da,db],[a,b,dc])
        self.a,self.b,self.da,self.db,self.dc=a,b,da,db,dc
        self.copies=DeviceCopies(driver)
        self.at=View(Buffer(driver,(batch,k,m)),(batch,k,m))
        self.bt=View(Buffer(driver,(batch,n,k)),(batch,n,k))
        self.left=GemmPlan(driver,Buffer,dc,self.bt,da,self.copies)
        self.right=GemmPlan(driver,Buffer,self.at,dc,db,self.copies)
        self.scratch_bytes=(a.elements+b.elements)*4+self.left.scratch_bytes+self.right.scratch_bytes

    def execute(self):
        disjoint_outputs([self.da,self.db],[self.a,self.b,self.dc])
        self.copies.transpose(self.a,self.at);self.copies.transpose(self.b,self.bt)
        self.left.execute();self.right.execute()
