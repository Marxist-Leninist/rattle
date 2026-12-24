#!/usr/bin/env python3
"""Standalone public-only synthetic fixture; no corpus or model dependency."""
import ctypes as C
import pathlib as P
import random,sys,time,json
root=P.Path(__file__).resolve().parent
rattle=C.CDLL(str(P.Path(sys.argv[1]).resolve() if len(sys.argv)>1 else root/'suffix.so'))
c=C.CDLL(str(P.Path(sys.argv[2]).resolve() if len(sys.argv)>2 else root/'c-lookup.so'))
ptr=C.POINTER(C.c_int64); size=C.c_size_t; u64=C.c_uint64
rattle.sg_suffix.argtypes=[ptr,size,ptr,size,u64,u64,ptr,size]
rattle.sg_suffix.restype=C.c_int64
c.suffix.argtypes=[ptr,ptr,C.c_int64,C.c_int64,ptr]; c.suffix.restype=C.c_int
def identifier(x):return 65<=x<=90 or 97<=x<=122 or 48<=x<=57 or x==95
def reference(x,y,b,t):
    o=[]
    for base in range(0,b*t,t):
        a=x[base:base+t]; z=y[base:base+t]
        for i in range(t):
            followers=[a[j] for j in range(4,i-31) if a[j-4:j]==a[i-3:i+1]] if i>=36 else []
            n=len(followers)
            cl=0 if not n else (1 if n==1 else 2 if min(followers)==max(followers) else 3)+3*all(map(identifier,a[i-3:i+1]))
            o.extend((followers.count(z[i]), sum((73*v+41)%256==z[i] for v in followers),cl,n))
    return o
def evaluate(x,y,b,t):
    a=(C.c_int64*len(x))(*x); z=(C.c_int64*len(y))(*y)
    out=(C.c_int64*(4*b*t))(); outc=(C.c_int64*(4*b*t))()
    assert rattle.sg_suffix(a,len(x),z,len(y),b,t,out,len(out))==0
    assert c.suffix(a,z,b,t,outc)==0
    expected=reference(x,y,b,t)
    assert list(out)==list(outc)==expected
    return b*t
rng=random.Random(182); count=0
for t in (1,2,3,4,31,32,35,36,37,64,95,96):
    for alphabet in (1,2,7,16,128,256):
        b=8; x=[rng.randrange(alphabet) for _ in range(b*t)]; y=[rng.randrange(256) for _ in x]
        count+=evaluate(x,y,b,t)
    for pattern in ([65],[65,66,67,68,65,69],[0,255,0,255]):
        b=1; x=[pattern[i%len(pattern)] for i in range(t)]
        count+=evaluate(x,x,b,t)
for v in (-1,256):
    a=(C.c_int64*96)(*([v]*96)); z=(C.c_int64*96)(); out=(C.c_int64*384)(*([-137]*384))
    assert rattle.sg_suffix(a,96,z,96,1,96,out,384)==-2
    assert list(out)==[-137]*384
a=(C.c_int64*96)(); out=(C.c_int64*384)(*([-137]*384))
assert rattle.sg_suffix(a,95,a,96,1,96,out,384)==-1
assert list(out)==[-137]*384
print(json.dumps(dict(synthetic_positions=count,integer_outputs=4*count,exact=True,invalid_guards=3)))
