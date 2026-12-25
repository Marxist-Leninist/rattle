"""Physical CUDA candidate only; module SHA and exact CC required, no CPU fallback."""
import ctypes as C,torch,pathlib,hashlib,argparse,json
from qualify import check,corpus_report
A=C.c_void_p
class Driver:
 def __init__(self,path,sha,arch):
  assert hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()==sha
  assert arch in (75,86) and torch.cuda.is_available() and torch.cuda.get_device_capability()==(arch//10,arch%10)
  torch.cuda.init();self.api=C.CDLL('libcuda.so.1');self.mod=A();self.f={}
  self.api.cuModuleLoad.argtypes=[C.POINTER(A),C.c_char_p];self.api.cuModuleGetFunction.argtypes=[C.POINTER(A),A,C.c_char_p]
  self.api.cuLaunchKernel.argtypes=[A,C.c_uint,C.c_uint,C.c_uint,C.c_uint,C.c_uint,C.c_uint,C.c_uint,A,C.POINTER(A),C.POINTER(A)]
  self.ok(self.api.cuModuleLoad(C.byref(self.mod),str(path).encode()))
  for n in ('validate','mix'):
   f=A();self.ok(self.api.cuModuleGetFunction(C.byref(f),self.mod,n.encode()));self.f[n]=f
 @staticmethod
 def ok(rc):
  if rc:raise RuntimeError(f'CUDA driver {rc}')
 def launch(self,n,rows,ts):
  assert 0<rows<=512 and all(t.is_cuda and t.is_contiguous() and t.device.index==torch.cuda.current_device() for t in ts)
  args=[A(t.data_ptr()) for t in ts]+[C.c_uint32(rows)];ap=(A*len(args))(*(C.cast(C.byref(q),A) for q in args))
  self.ok(self.api.cuLaunchKernel(self.f[n],(rows+31)//32,1,1,32,1,1,0,A(torch.cuda.current_stream().cuda_stream),ap,None))
 def predict(self,z):
  assert z.shape[0]==4 and z.shape[-1]==256 and z.dtype==torch.float32 and z.is_cuda and z.is_contiguous()
  n=z.shape[1];status=torch.empty((n,),device=z.device,dtype=torch.int32)
  self.launch('validate',n,(z,status))
  if not torch.all(status==1).item():raise ValueError('unsupported logits domain')
  w=torch.empty((n,256),device=z.device,dtype=z.dtype);p=torch.empty_like(w)
  self.launch('mix',n,(z,status,w,p));return p
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--cubin',required=True);ap.add_argument('--sha',required=True);ap.add_argument('--arch',required=True,type=int,choices=[75,86]);ap.add_argument('--out',required=True);a=ap.parse_args()
 d=Driver(a.cubin,a.sha,a.arch);g=torch.Generator().manual_seed(20261225);rows=[]
 for r in (1,2,7,32,128,512):
  for s in (0.,.001,1.,8.,16.,31.99):
   z=torch.rand(4,r,256,generator=g)*s;z[0]+=4.;z[1]-=6.;z[2]+=12.;z[3]-=4.
   p=d.predict(z.cuda()).cpu();rows.append(check(z,p))
 z=torch.zeros((4,1,256),device='cuda')
 for val in (float('nan'),float('inf'),-float('inf'),32.01):
  z[0,0,0]=val
  try:d.predict(z)
  except ValueError:pass
  else:raise RuntimeError('invalid row accepted')
 pathlib.Path(a.out).write_text(json.dumps({'device':torch.cuda.get_device_name(),'cc':torch.cuda.get_device_capability(),'cases':rows,'rejects':4},indent=2)+'\n')
if __name__=='__main__':main()
