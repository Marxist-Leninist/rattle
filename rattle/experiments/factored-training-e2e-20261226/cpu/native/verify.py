import ctypes as C
import hashlib
import json
import time
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
F32=C.POINTER(C.c_float)
I32=C.POINTER(C.c_int32)
libs={}
for name in ("rattle","c"):
    path=ROOT/("librattle_scatter.so" if name=="rattle" else "libc_scatter.so")
    fun=C.CDLL(str(path)).embedding_scatter
    fun.argtypes=[F32,F32,I32,C.c_uint64,C.c_uint64,C.c_uint64]
    fun.restype=C.c_uint64
    libs[name]=(fun,hashlib.sha256(path.read_bytes()).hexdigest())
def fp(a):return a.ctypes.data_as(F32)
def ip(a):return a.ctypes.data_as(I32)
def bits(a):return a.view(np.uint32)
checked_words=0
cases=0
rng=np.random.default_rng(202612260826)
def check(dst,values,ids,label):
    global checked_words,cases
    dst=np.ascontiguousarray(dst,dtype=np.float32)
    values=np.ascontiguousarray(values,dtype=np.float32)
    ids=np.ascontiguousarray(ids,dtype=np.int32)
    expected=dst.copy()
    with np.errstate(all="ignore"):
        np.add.at(expected,ids,values)
    for name,(fun,_) in libs.items():
        actual=dst.copy()
        before_v=values.tobytes();before_i=ids.tobytes()
        rc=fun(fp(actual),fp(values),ip(ids),len(ids),len(dst),dst.shape[1])
        assert rc==values.size,(name,label,"return",rc)
        assert np.array_equal(bits(actual),bits(expected)),(name,label,"bits")
        assert values.tobytes()==before_v and ids.tobytes()==before_i,(name,label,"input modified")
        checked_words+=actual.size
    cases+=1
for tokens,vocab,width in [(1,1,1),(7,1,3),(17,5,7),(31,17,15),(64,256,255),
                           (512,256,256),(129,257,257),(1025,65,33),
                           (19,3,1024),(1,1024,1),(513,11,65),(127,31,129)]:
    for mode in ("random","same","alternating","sorted"):
        ids=rng.integers(0,vocab,size=tokens,dtype=np.int32)
        if mode=="same":ids[:]=vocab-1
        if mode=="alternating":ids[:]=np.arange(tokens,dtype=np.int32)%min(vocab,2)
        if mode=="sorted":ids.sort()
        dst=rng.normal(0,.1,(vocab,width)).astype(np.float32)
        values=rng.normal(0,.2,(tokens,width)).astype(np.float32)
        check(dst,values,ids,(tokens,vocab,width,mode))
check(np.zeros((2,3),np.float32),
      np.array([[1e8,1e8,1e-38],[-1e8,1,1e-38],[1,-1e8,-1e-38]],np.float32),
      np.array([0,0,0],np.int32),"ordered cancellation")
check(np.full((3,7),-0.,np.float32),np.zeros((19,7),np.float32),
      np.array([i%3 for i in range(19)],np.int32),"signed zeros")
check(np.zeros((2,5),np.float32),
      np.array([[1e-40,-1e-40,3e38,-3e38,0],[1e-40,-1e-40,3e38,-3e38,-0.],
                [-1e-40,1e-40,-3e38,3e38,0]],np.float32),
      np.zeros(3,np.int32),"subnormal and overflow")

rejections=[]
for name,(fun,_) in libs.items():
    dst=np.arange(32,dtype=np.float32).reshape(4,8)
    values=np.ones((7,8),np.float32)
    ids=np.array([0,1,2,3,0,1,2],np.int32)
    orig=dst.copy()
    variants=[]
    common=(fp(dst),fp(values),ip(ids),7,4,8)
    def reject(label,args):
        before=[a.tobytes() for a in (dst,values,ids)]
        assert fun(*args)==0,(name,label,"accepted")
        assert before==[a.tobytes() for a in (dst,values,ids)],(name,label,"mutated")
        rejections.append(name+":"+label)
    reject("zero tokens",(fp(dst),fp(values),ip(ids),0,4,8))
    reject("zero vocab",(fp(dst),fp(values),ip(ids),7,0,8))
    reject("zero width",(fp(dst),fp(values),ip(ids),7,4,0))
    reject("tokens bound",(fp(dst),fp(values),ip(ids),1048577,4,8))
    reject("vocab bound",(fp(dst),fp(values),ip(ids),7,65536,8))
    reject("width bound",(fp(dst),fp(values),ip(ids),7,4,65536))
    reject("input multiplication",(fp(dst),fp(values),ip(ids),1048576,4,65535))
    reject("output multiplication",(fp(dst),fp(values),ip(ids),7,65535,65535))
    for which in range(3):
        args=list(common);args[which]=C.cast(0,F32 if which<2 else I32)
        reject("null "+str(which),args)
        args=list(common);args[which]=C.cast((dst,values,ids)[which].ctypes.data+1,F32 if which<2 else I32)
        reject("unaligned "+str(which),args)
        args=list(common);args[which]=C.cast((1<<48)-4,F32 if which<2 else I32)
        reject("range overflow "+str(which),args)
    reject("dst values alias",(fp(dst),fp(dst),ip(ids),7,4,8))
    reject("dst ids alias",(fp(dst),fp(values),C.cast(fp(dst),I32),7,4,8))
    reject("values ids alias",(fp(dst),fp(values),C.cast(fp(values),I32),7,4,8))
    for offset in (0,len(ids)-1):
        old=ids[offset]
        ids[offset]=-1;reject("negative id "+str(offset),common)
        ids[offset]=4;reject("large id "+str(offset),common)
        ids[offset]=old
    assert np.array_equal(bits(dst),bits(orig))
# These wrong schedules are detectable on fixed adversarial inputs.
mutants={}
ids=np.zeros(3,np.int32)
vals=np.array([[1e8],[-1e8],[1]],np.float32)
oracle=np.zeros((1,1),np.float32)
np.add.at(oracle,ids,vals)
rev=np.zeros_like(oracle);np.add.at(rev,ids[::-1],vals[::-1])
mutants["reverse-token-order-rejected"]=not np.array_equal(bits(oracle),bits(rev))
repeat=np.zeros((1,1),np.float32);v=np.array([[1],[2],[4]],np.float32)
np.add.at(repeat,ids,v)
overwrite=np.zeros_like(repeat);overwrite[ids]=v
mutants["overwrite-repeated-ids-rejected"]=not np.array_equal(bits(repeat),bits(overwrite))
assert all(mutants.values())
result={"correctness":"passed","positive_cases":cases,"native_invocations":cases*len(libs),
        "bitwise_compared_output_words":checked_words,"rejection_checks":len(rejections),
        "rejection_details":rejections,"mutant_controls":mutants,
        "binaries":{k:v[1] for k,v in libs.items()},
        "proof_scope":"Empirical native FP32 and rejection tests. The raw-pointer FFI, allocated extent, compiler and full floating-point semantics are not proved. Rattle native link uses --unproved; no Rust compiler or fallback was used."}
(ROOT/"verification.json").write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
