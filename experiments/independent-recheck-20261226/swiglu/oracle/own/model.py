#!/usr/bin/env python3
"""Own float32 model of the published sm_75 SwiGLU kernel (transcribed from the decoded instruction words).
   00c0 FMUL     R0 = x * a          (IEEE RN, no FTZ: body 0x400000)
   00d0 MUFU.EX2 R0 = 2**R0          (hardware SFU; MODELLED as correctly rounded)
   00e0 FADD.FTZ R0 = R0 + b         (RN; FTZ variant modelled separately)
   00f0 MUFU.RCP R9 = 1/R0           (hardware SFU; MODELLED as correctly rounded)
   0100 FMUL     R8 = x * gate       (IEEE RN, no FTZ)
   0110 FMUL     R9 = R8 * R9        (IEEE RN, no FTZ)
   0120 STG      out = R9
 The kernel contains NO FFMA.  mul/add are done in float64 and rounded once to float32: for float32 operands the
 float64 product is exact (48 bits) and for +,/ the double rounding is innocuous (53 >= 2*24+2), so these are the
 exactly rounded binary32 results.  exp2 is float64 np.exp2 rounded to float32 (correctly rounded except when the
 float64 value falls within 1 double-ulp of a float32 rounding boundary; checked against mpmath on a subset)."""
import numpy as np, math
f32=np.float32; f64=np.float64
A32=f32(-math.log2(math.e)); ONE=f32(1.0)
def mul32(a,b):
    with np.errstate(all='ignore'): return (np.asarray(a,f32).astype(f64)*np.asarray(b,f32).astype(f64)).astype(f32)
def add32(a,b):
    with np.errstate(all='ignore'): return (np.asarray(a,f32).astype(f64)+np.asarray(b,f32).astype(f64)).astype(f32)
def ex2_cr(t):
    with np.errstate(all='ignore'): return np.exp2(np.asarray(t,f32).astype(f64)).astype(f32)
def rcp_cr(t):
    with np.errstate(all='ignore'): return (1.0/np.asarray(t,f32).astype(f64)).astype(f32)
TINY=f32(1.17549435e-38)
def flush(v):  # sign-preserving flush of subnormals to zero
    v=np.asarray(v,f32); sub=(np.abs(v)<TINY)&(v!=0); return np.where(sub,np.copysign(f32(0),v),v).astype(f32)
def nudge(v,k):  # move k float32 steps (k may be negative)
    v=np.asarray(v,f32).copy()
    for _ in range(abs(k)): v=np.nextafter(v,f32(np.inf) if k>0 else f32(-np.inf)).astype(f32)
    return v
def kernel(x,g,a=A32,b=ONE,ex2=ex2_cr,rcp=rcp_cr,ftz_add=False,ftz_mufu=False,dex=0,drc=0):
    x=np.asarray(x,f32); g=np.asarray(g,f32)
    t0=mul32(x,a)
    t1=ex2(t0)
    if dex: t1=np.where(np.isfinite(t1)&(t1>0),nudge(t1,dex),t1).astype(f32)
    if ftz_mufu: t1=flush(t1)
    if ftz_add: t2=flush(add32(flush(t1),flush(np.broadcast_to(f32(b),t1.shape))))
    else: t2=add32(t1,b)
    t3=rcp(t2)
    if drc: t3=np.where(np.isfinite(t3)&(t3>0),nudge(t3,drc),t3).astype(f32)
    if ftz_mufu: t3=flush(t3)
    t4=mul32(x,g)
    return mul32(t4,t3)
def ref64(x,g):
    x=np.asarray(x,f32).astype(f64); g=np.asarray(g,f32).astype(f64)
    with np.errstate(all='ignore'): return g*x/(1.0+np.exp(-x))
def ulp32(v):
    a=np.abs(np.asarray(v,f64))
    with np.errstate(all='ignore'): e=np.floor(np.log2(np.maximum(a,2.0**-149)))
    e=np.clip(e,-126,127); return np.ldexp(1.0,(e-23).astype(np.int64))
def ordint(v):
    i=np.asarray(v,f32).view(np.int32).astype(np.int64); return np.where(i<0,-(i&0x7fffffff),i)
def ulp_err(out,ref):
    with np.errstate(all='ignore'): return np.abs(np.asarray(out,f32).astype(f64)-ref)/ulp32(ref)
# ---- exact fma for float32 operands (round-to-odd in float64, then one RN to float32) ----
def fma32(a,b,c):
    a=np.asarray(a,f32).astype(f64); b=np.asarray(b,f32).astype(f64); c=np.broadcast_to(np.asarray(c,f32).astype(f64),np.broadcast(a,b).shape)
    with np.errstate(all='ignore'):
        p=a*b                      # exact
        s=p+c; bb=s-p; e=(p-(s-bb))+(c-bb)   # TwoSum: s+e == p+c exactly (finite case)
        bits=s.view(np.int64) if s.flags['C_CONTIGUOUS'] else np.ascontiguousarray(s).view(np.int64)
        even=(bits&1)==0
        need=np.isfinite(s)&np.isfinite(e)&(e!=0)&even
        toward=np.where((e>0),np.inf,-np.inf)
        s2=np.where(need,np.nextafter(s,toward),s)
        return s2.astype(f32)
# ---- existing three-kernel composition (modes 4, 1, 7 of the base emitter, as launched by verify_gpu.py) ----
def composition(x,z,a=A32):
    x=np.asarray(x,f32); z=np.asarray(z,f32); zero=np.zeros_like(x)
    # mode 4 'exp2' (a=A,b=0, z=0): FADD.FTZ R0=(-z)+x ; FFMA.FTZ R0=R0*a+b ; MUFU.EX2
    d=flush(add32(flush(-zero),flush(x)))
    t=flush(fma32(flush(d),flush(np.broadcast_to(a,x.shape)),f32(0)))
    e=ex2_cr(t)
    # mode 1 'mul' (a=1,b=0): FFMA R0=x*z+b (no FTZ) ; FMUL R9=R0*a (no FTZ)
    s=mul32(fma32(x,z,f32(0)),f32(1))
    # mode 7 'rcp' (x:=s, z:=e, a=1,b=1): FADD.FTZ R8=e+b ; MUFU.RCP R9=1/R8 ; FMUL.FTZ R0=s*a ; FMUL.FTZ R9=R0*R9
    r8=flush(add32(flush(e),f32(1))); r9=rcp_cr(r8)
    r0=flush(mul32(flush(s),f32(1)))
    return flush(mul32(flush(r0),flush(r9)))
