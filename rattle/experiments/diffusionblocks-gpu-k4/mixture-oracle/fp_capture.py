"""Capture actual original affine/Euler/VJP bit outputs; no CPU fallback on GPU."""
import argparse,ctypes as C,struct,json,pathlib,hashlib,importlib.util
from fp_oracle import make
P=pathlib.Path;U=C.c_uint64;F=C.c_float;A=C.c_void_p
def sha(p):return hashlib.sha256(P(p).read_bytes()).hexdigest()
def fl(bits):return struct.unpack('<f',struct.pack('<I',bits))[0]
def cpu(path,digest,cases):
 assert sha(path)==digest
 lib=C.CDLL(str(path))
 for name,sig in [('db_blend',[U,A,A,F,F,A]),('db_blend_backward',[U,A,F,F,A,A]),('db_euler',[U,A,A,F,F,A])]:
  f=getattr(lib,name);f.argtypes=sig;f.restype=C.c_uint8
 result=[]
 for c in cases:
  args=c['args'];a=C.c_uint32(args[0]);b=C.c_uint32(args[1]);o=C.c_uint32(0x7fc00000);q=C.c_uint32(0x7fc00000)
  if c['op']=='blend':rc=lib.db_blend(1,C.byref(a),C.byref(b),fl(args[2]),fl(args[3]),C.byref(o))
  elif c['op']=='euler':rc=lib.db_euler(1,C.byref(a),C.byref(b),fl(args[2]),fl(args[3]),C.byref(o))
  elif c['op']=='vjp':rc=lib.db_blend_backward(1,C.byref(a),fl(args[1]),0.,C.byref(o),C.byref(q))
  else:raise ValueError(c)
  assert rc==1;result.append(o.value)
 return result
def gpu(native_path,native_sha,ptx_path,ptx_sha,arch,cases):
 import torch
 assert sha(native_path)==native_sha and sha(ptx_path)==ptx_sha
 assert torch.cuda.is_available() and torch.cuda.get_device_capability()==(arch//10,arch%10)
 spec=importlib.util.spec_from_file_location('qualified_dblock_native',native_path);n=importlib.util.module_from_spec(spec);spec.loader.exec_module(n);n.load(ptx_path)
 result={}
 def tensor(bits):return torch.tensor([b if b<1<<31 else b-2**32 for b in bits],dtype=torch.int32,device='cuda').view(torch.float32)
 def read(x):return [(v+2**32)%(2**32) for v in x.view(torch.int32).cpu().flatten().tolist()]
 for op in ('blend','vjp'):
  ids=[i for i,c in enumerate(cases) if c['op']==op];vals=[cases[i]['args'] for i in ids]
  aa=tensor([q[0] for q in vals]).reshape(-1,1)
  if op=='blend':
   bb=tensor([q[1] for q in vals]).reshape(-1,1);wa=tensor([q[2] for q in vals]);wb=tensor([q[3] for q in vals]);o=n.blend(aa,bb,wa,wb)
  else:
   wa=tensor([q[1] for q in vals]);wb=torch.zeros_like(wa);o=torch.empty_like(aa);q=torch.empty_like(aa)
   n.launch('db_gpu_blend_backward',aa.numel(),[n.ptr(aa),n.ptr(o),n.ptr(wa),n.ptr(wb),n.ptr(q),n.u(aa.numel()),n.u(1)])
  result.update(zip(ids,read(o)))
 # Same scalar sigma/next are kernel ABI, no changing semantics to batch distinct values.
 ids=[i for i,c in enumerate(cases) if c['op']=='euler'];vals=[cases[i]['args'] for i in ids]
 za=tensor([q[0] for q in vals]);da=tensor([q[1] for q in vals]);out=torch.empty_like(za)
 for j,q in enumerate(vals):
  n.launch('db_gpu_euler',1,[n.ptr(za[j:j+1]),n.ptr(da[j:j+1]),n.ptr(out[j:j+1]),n.u(1),n.f(fl(q[2])),n.f(fl(q[3]))])
 result.update(zip(ids,read(out)));assert len(result)==len(cases)
 return [result[i] for i in range(len(cases))]
def main():
 p=argparse.ArgumentParser();p.add_argument('--device',choices=['cpu','cuda'],required=True);p.add_argument('--lib');p.add_argument('--lib-sha');p.add_argument('--native');p.add_argument('--native-sha');p.add_argument('--ptx');p.add_argument('--ptx-sha');p.add_argument('--arch',type=int,choices=[75,86]);p.add_argument('--out',required=True);a=p.parse_args()
 cases=make()
 got=cpu(a.lib,a.lib_sha,cases) if a.device=='cpu' else gpu(a.native,a.native_sha,a.ptx,a.ptx_sha,a.arch,cases)
 P(a.out).write_text(json.dumps(got)+'\n')
if __name__=='__main__':main()
