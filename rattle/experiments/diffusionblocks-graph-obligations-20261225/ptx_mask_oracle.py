"""Text-level interpreter of the exact pinned db_gpu_mask PTX subset.
No GPU, ptxas, driver, FFI, compiler, allocator or CTA scheduling proof.
"""
import hashlib,json,re
from pathlib import Path
import numpy as np

p=Path(__file__).with_name("mask_ptx_excerpt.ptx")
src=p.read_bytes()
assert hashlib.sha256(src).hexdigest()=="b9b753b960b791c7a60b8fd6061899fc1af19b8e260048ac4db9ee352eb7d49e"
def parse(txt):
 body=txt[txt.index('{')+1:txt.rindex('}')]
 ops=[];labels={}
 for fragment in body.split(';'):
  f=fragment.strip()
  if not f:continue
  if f.startswith(".reg"):continue
  if ":" in f:
   label, f=f.split(":",1);labels[label.strip()]=len(ops);f=f.strip()
  if not f:continue
  cond=None
  if f.startswith("@"):cond,f=f.split(None,1)
  tok=f.split(None,1); args=tok[1].replace(" ","").split(",") if len(tok)>1 else []
  ops.append((cond,tok[0],args))
 return ops,labels

def run(program,t,n,allocated):
 ops,labels=parse(program)
 lanes=((max(n,1)+127)//128)*128
 assert lanes<=131072
 idx=np.arange(lanes,dtype=np.uint64)
 registers={}; pred={};pc=np.zeros(lanes,dtype=np.int32)
 base=65536
 out=np.zeros(allocated,dtype=np.uint8);writes=np.zeros(allocated,dtype=np.uint8)
 params={"[po]":base,"[pt]":t,"[pn]":n}
 for steps in range(128):
  if not np.any(pc>=0):break
  for ip,(cond,op,args) in enumerate(ops):
   ix=np.flatnonzero(pc==ip)
   if not ix.size:continue
   pc[ix]=ip+1
   if cond:
    neg=cond.startswith("@!");flag=pred[cond[2:] if neg else cond[1:]][ix]
    ix=ix[~flag if neg else flag]
   if not ix.size:continue
   def value(a):
    if a in params:return np.uint64(params[a])
    if a=="%ctaid.x":return idx[ix]//128
    if a=="%ntid.x":return np.uint64(128)
    if a=="%tid.x":return idx[ix]%128
    if a.startswith("%p"):return pred[a][ix]
    if a.startswith("%"):return registers[a][ix]
    return np.uint64(int(a))
   def reg(a,b,lo=False):
    if a not in registers:registers[a]=np.zeros(lanes,dtype=np.uint64)
    registers[a][ix]=b & np.uint64(0xffffffff) if lo else b
   def pr(a,b):
    if a not in pred:pred[a]=np.zeros(lanes,dtype=bool)
    pred[a][ix]=b
   if op=="ret":pc[ix]=-1
   elif op=="bra":pc[ix]=labels[args[0]]
   elif op.startswith("ld.param."):reg(args[0],value(args[1]),op.endswith("u32"))
   elif op.startswith("setp."):
    a,b=value(args[1]),value(args[2]);kind=op.split(".")[1]
    pr(args[0],{"lt":np.less,"le":np.less_equal,"eq":np.equal,"ne":np.not_equal,"gt":np.greater,"ge":np.greater_equal}[kind](a,b))
   elif op=="and.pred":pr(args[0],value(args[1])&value(args[2]))
   elif op=="shl.b32":reg(args[0],value(args[1])<<value(args[2]),True)
   elif op=="mul.lo.u32":reg(args[0],value(args[1])*value(args[2]),True)
   elif op=="mad.lo.u32":reg(args[0],value(args[1])*value(args[2])+value(args[3]),True)
   elif op=="mov.u32":reg(args[0],value(args[1]),True)
   elif op=="div.u32":reg(args[0],value(args[1])//value(args[2]),True)
   elif op=="rem.u32":reg(args[0],value(args[1])%value(args[2]),True)
   elif op in ("add.u32","add.u64"):reg(args[0],value(args[1])+value(args[2]),op.endswith("u32"))
   elif op=="cvt.u64.u32":reg(args[0],value(args[1]))
   elif op=="st.global.u8":
    addr=np.asarray(value(args[0][1:-1]))-base; val=value(args[1])
    assert np.all(addr<allocated),("out-of-bounds",t,n)
    assert np.all(val<=255)
    np.add.at(writes,addr.astype(np.int64),1);out[addr.astype(np.int64)]=val
   else:raise AssertionError("unknown opcode "+op)
 else:raise AssertionError("instruction bound exceeded")
 assert not np.any(pc>=0)
 return out,writes,lanes

def ref(t):
 a=np.zeros((2*t,2*t),dtype=np.uint8)
 for r in range(t):a[r,:r+1]=1
 for i in range(t):a[t+i,:i+1]=1;a[t+i,t+i]=1
 return a.ravel()
source=src.decode()
positive=0;launches=0;pad=0
for t in range(1,129):
 n=4*t*t;out,w,lanes=run(source,t,n,n)
 assert np.array_equal(out,ref(t));assert np.all(w==1)
 positive+=n;launches+=lanes;pad+=lanes-n
for t,n in ((0,128),(129,66564),(2,15),(4,0)):
 assert not np.any(run(source,t,n,max(n,1))[1])
mutants={}
for name,old,new in (("remove_noisy_self","setp.eq.u32 %p1,%r7,%r8;@%p1 mov.u32 %r9,1","setp.eq.u32 %p1,%r7,%r8;@%p1 mov.u32 %r9,0"),("allow_future_clean","and.pred %p4,%p2,%p3","and.pred %p4,%p2,%p2")):
 assert source.count(old)==1
 mutant=source.replace(old,new)
 mismatch=0
 for t in (1,2,7,32,128):
  n=4*t*t;out,w,_=run(mutant,t,n,n)
  mismatch+=int(np.count_nonzero(out!=ref(t)))
 assert mismatch>0;mutants[name]=mismatch
print(json.dumps({"source_sha256":hashlib.sha256(src).hexdigest(),"parsed_ptx_instructions":len(parse(source)[0]),"logical_cells":positive,"simulated_cuda_lanes":launches,"padding_lanes_no_store":pad,"guard_invalid_launch_cases":4,"mutant_subset_mismatches":mutants},indent=2,sort_keys=True))
