#!/usr/bin/env python3
"""Actual LastKV native-SASS qualification. Torch is allocation/reference/timing only."""
import ctypes as C
import hashlib,json,math,statistics,struct,subprocess,time
from pathlib import Path
import numpy as np
import torch
from verify_candidate import weights,bits,mul,add
B=Path(__file__).resolve().parent;O=B/'out';O.mkdir(exist_ok=True)
EXPECTED='e7bf2d251cf4696a7b612fae096b02d8da005a4a78ef62ac9ca7947328c10150'

class Driver:
 def __init__(self):
  assert torch.cuda.get_device_capability()==(7,5),'sm75 only; no fallback'
  torch.empty(1,device='cuda')
  self.elf=B/'lastkv_emitter.elf';self.receipt=json.loads((B/'build_receipt.json').read_text())
  assert hashlib.sha256(self.elf.read_bytes()).hexdigest()==self.receipt['emitter_sha256']
  self.cu=C.CDLL('libcuda.so.1')
  self.cu.cuModuleLoadData.argtypes=[C.POINTER(C.c_void_p),C.c_void_p]
  self.cu.cuModuleGetFunction.argtypes=[C.POINTER(C.c_void_p),C.c_void_p,C.c_char_p]
  self.cu.cuLaunchKernel.argtypes=[C.c_void_p]+[C.c_uint]*7+[C.c_void_p,C.POINTER(C.c_void_p),C.c_void_p]
  self.modules={};self.functions={};self.hashes={}
  for mode in [4,0]:
   r=subprocess.run([str(self.elf)],input=bytes([mode]),capture_output=True)
   assert r.returncode==0 and len(r.stdout)==2984
   h=hashlib.sha256(r.stdout).hexdigest();assert h==self.receipt['cubin_hashes'][str(mode)]
   if mode==4:assert h==EXPECTED
   (O/f'mode{mode}.cubin').write_bytes(r.stdout);self.hashes[str(mode)]=h
   self.load(str(mode),r.stdout)
 def load(self,name,raw):
  buf=C.create_string_buffer(raw);module=C.c_void_p();fn=C.c_void_p()
  assert self.cu.cuModuleLoadData(C.byref(module),C.cast(buf,C.c_void_p))==0
  assert self.cu.cuModuleGetFunction(C.byref(fn),module,b'rgpu_tensor_f32')==0
  self.modules[name]=module;self.functions[name]=fn
 def guard(self,blocks,threads,n,out,x,z):
  r=subprocess.run([str(self.elf)],input=b'\x63'+struct.pack('<6Q',blocks,threads,n,out,x,z),capture_output=True)
  assert not r.stdout
  return r.returncode==0
 def prepare(self,x,z,y,a,b,extra=0,threads=256,name='4'):
  if any(t.dtype!=torch.float32 or t.device.type!='cuda' or not t.is_contiguous() for t in (x,z,y)):raise ValueError('contiguous CUDA FP32 required')
  if x.shape!=z.shape or y.numel()<x.numel():raise ValueError('shape/output capacity')
  if not all(math.isfinite(float(v)) for v in (a,b)):raise ValueError('finite coefficients')
  if not bool(torch.isfinite(x).all()) or not bool(torch.isfinite(z).all()):raise ValueError('finite valid inputs')
  n=x.numel();blocks=(n+threads-1)//threads+extra
  if not self.guard(blocks,threads,n,y.data_ptr(),x.data_ptr(),z.data_ptr()):raise ValueError('launch guard')
  p=[C.c_uint64(t.data_ptr()) for t in (y,x,z)]+[C.c_float(float(a)),C.c_float(float(b)),C.c_uint32(n)]
  args=(C.c_void_p*6)(*[C.addressof(v) for v in p])
  def run():
   assert self.cu.cuLaunchKernel(self.functions[name],blocks,1,1,threads,1,1,0,C.c_void_p(torch.cuda.current_stream().cuda_stream),args,None)==0
  run.keepalive=(p,args,x,z,y)
  return run
 def merge_pages(self,m0,z0,x,m1,z1,z):
  a,b=weights(m0,z0,m1,z1)
  if a is None:
   if z is None or not bool(torch.isfinite(z).all()):raise ValueError('valid nonempty page required')
   return z.clone(),'copy_right'
  if b is None:
   if x is None or not bool(torch.isfinite(x).all()):raise ValueError('valid nonempty page required')
   return x.clone(),'copy_left'
  if x is None or z is None:raise ValueError('nonempty storage missing')
  out=torch.empty_like(x);self.prepare(x,z,out,a,b)();return out,'native_mix'

def exact_output(y,expected):
 actual=y.detach().cpu().numpy()
 assert np.array_equal(actual.view(np.uint32),expected.view(np.uint32)),{
  'mismatches':int(np.count_nonzero(actual.view(np.uint32)!=expected.view(np.uint32))),
  'actual_first':actual[:8].tolist(),'expected_first':expected[:8].tolist()}
 return actual

def correctness(d):
 rows=[];values=0;spot=0;fused_differences=0;subnormals=0
 sizes=[1,2,31,32,33,127,128,129,255,256,257,1023,1024,1025,4093,65537]
 for seed in [417,991,20261226]:
  rng=np.random.default_rng(seed)
  for n in sizes:
   xn=(rng.normal(size=n)*100).astype(np.float32);zn=(rng.normal(size=n)*100).astype(np.float32)
   xn[::11]=np.float32(-0.);zn[::13]=np.nextafter(np.float32(0),np.float32(1));subnormals+=len(zn[::13])
   a,b=weights(float(rng.uniform(-20,20)),float(rng.uniform(.25,100)),float(rng.uniform(-20,20)),float(rng.uniform(.25,100)))
   expected=np.float32(np.float32(xn*a)+np.float32(zn*b))
   for i in range(min(8,n)):
    assert bits(expected[i])==add(mul(bits(xn[i]),bits(a)),mul(bits(zn[i]),bits(b)));spot+=1
   x=torch.from_numpy(xn).cuda();z=torch.from_numpy(zn).cuda()
   store=torch.full((n+128,),12345.25,device='cuda',dtype=torch.float32);y=store[64:64+n]
   d.prepare(x,z,y,a,b,extra=1)();actual=exact_output(y,expected)
   assert bool(torch.all(store[:64]==12345.25)) and bool(torch.all(store[64+n:]==12345.25))
   legacy=torch.empty_like(x);d.prepare(x,z,legacy,a,b,name='0')()
   fused_differences+=int(np.count_nonzero(legacy.cpu().numpy().view(np.uint32)!=expected.view(np.uint32)))
   ref=xn.astype(np.float64)*float(a)+zn.astype(np.float64)*float(b)
   rows.append({'seed':seed,'n':n,'a':float(a),'b':float(b),'bit_exact_separate_fp32':True,'guards_ok':True,'max_abs_error_unrounded':float(np.max(np.abs(actual.astype(np.float64)-ref)))})
   values+=n
 edge_bits=np.array([0,0x80000000,1,0x80000001,0x007fffff,0x807fffff,0x00800000,0x80800000,0x3f800000,0xbf800000,0x3f800001,0xbf800001,0x7f7fffff,0xff7fffff],dtype=np.uint32)
 edge=edge_bits.view(np.float32);xn=np.repeat(edge,len(edge));zn=np.tile(edge,len(edge))
 for a,b in [(0.,1.),(1.,0.),(.5,.5),(.25,.75),(2**-24,1.-2**-24)]:
  a,b=np.float32(a),np.float32(b);expected=np.float32(np.float32(xn*a)+np.float32(zn*b))
  assert np.isfinite(expected).all()
  x=torch.from_numpy(xn).cuda();z=torch.from_numpy(zn).cuda();y=torch.empty_like(x)
  run=d.prepare(x,z,y,a,b,extra=1);run();exact_output(y,expected)
  rows.append({'edge_n':len(edge)**2,'a':float(a),'b':float(b),'bit_exact_separate_fp32':True});values+=len(xn)
 first=y.clone()
 for _ in range(128):run()
 assert torch.equal(y.view(torch.int32),first.view(torch.int32))
 raw=bytearray((O/'mode4.cubin').read_bytes());off=1664+14*16;lo,hi=struct.unpack_from('<QQ',raw,off)
 struct.pack_into('<QQ',raw,off,(lo&~(255<<32))|(9<<32),hi);d.load('wrong_add_operand',bytes(raw))
 x=torch.linspace(-8,8,257,device='cuda');z=torch.full_like(x,2.);bad=torch.empty_like(x)
 d.prepare(x,z,bad,.25,.75,name='wrong_add_operand')()
 assert not torch.allclose(bad,x*.25+z*.75)
 raw=bytearray((O/'mode4.cubin').read_bytes());off=1664+14*16+8;hi=struct.unpack_from('<Q',raw,off)[0]
 assert (hi>>41)&15==15
 struct.pack_into('<Q',raw,off,(hi&~(15<<41))|(4<<41))
 assert hashlib.sha256(raw).hexdigest()=='da777ff982bf9093fd645d304b85fe163871743d2e0c435a4172500e967ce8e7'
 d.load('rejected_original_stall4',bytes(raw))
 x=torch.tensor([2.,-2.,1.,-1.,2.5,9.],device='cuda');z=torch.tensor([4.,3.,-1.,1.,4.,-5.],device='cuda');bad=torch.empty_like(x)
 d.prepare(x,z,bad,.25,.75,name='rejected_original_stall4')()
 expected=x*.25+z*.75;actual=bad.cpu().numpy();reference=expected.cpu().numpy()
 assert not np.array_equal(actual.view(np.uint32),reference.view(np.uint32))
 witness={'candidate_sha256':hashlib.sha256(raw).hexdigest(),'x':x.cpu().tolist(),'z':z.cpu().tolist(),'a':.25,'b':.75,'actual':actual.tolist(),'expected':reference.tolist(),'matches_only_first_product':bool(torch.equal(bad,x*.25)),'nonzero_arithmetic_mismatches':int(np.count_nonzero(actual!=reference))}
 assert witness['matches_only_first_product'] and witness['nonzero_arithmetic_mismatches']>0
 invalid=[('zero_blocks',(0,256,1,4096,8192,12288)),('too_many_blocks',(65536,256,1,4096,8192,12288)),('too_few_threads',(1,16,1,4096,8192,12288)),('unaligned_threads',(1,33,1,4096,8192,12288)),('coverage',(1,256,257,4096,8192,12288)),('null',(1,256,1,0,8192,12288)),('unaligned_address',(1,256,1,4096,8193,12288)),('address_overflow',(1,256,1,2**64-4,8192,12288)),('zero_n',(1,256,0,4096,8192,12288)),('large_n',(65535,1024,2**30+1,4096,8192,12288))]
 assert d.guard(1,256,1,4096,8192,12288)
 for name,args in invalid:assert not d.guard(*args),name
 rejected=[]
 for value in [float('nan'),float('inf'),-float('inf')]:
  x=torch.tensor([value],device='cuda');z=torch.ones_like(x);y=torch.empty_like(x)
  try:d.prepare(x,z,y,.5,.5)
  except ValueError:rejected.append(str(value))
  else:raise AssertionError('Nonfinite input admitted')
 assert fused_differences>0
 return {'cases':len(rows),'values':values,'records':rows,'independent_rational_spot_checks':spot,'subnormal_input_controls':subnormals,'bit_differences_from_old_fused_mode0':fused_differences,'deterministic_128_repeats':True,'wrong_add_operand_mutant_detected':True,'original_stall4_physical_negative_control':witness,'invalid_launches_rejected':[n for n,_ in invalid],'nonfinite_valid_inputs_rejected':rejected,'scope':'Sampled finite inputs including signed zero, normal/subnormal boundaries and largest finite FP32; finite separately rounded results. No exhaustive all-input, physical latency or driver theorem.'}

def attention(d):
 rng=np.random.default_rng(90426);maxerr=0.;words=0;dispatch={};rows=[]
 for i in range(180):
  n0=(0,1,7,19,33)[i%5];n1=(1,0,13,5,64)[(i//5)%5]
  if not n0+n1:n1=1
  width=(1,8,32,128)[i%4];q=rng.normal(size=width);k0=rng.normal(size=(n0,width));k1=rng.normal(size=(n1,width))
  score0=k0@q/math.sqrt(width)+rng.uniform(-80,80);score1=k1@q/math.sqrt(width)+rng.uniform(-80,80)
  v0=rng.normal(size=(n0,width));v1=rng.normal(size=(n1,width))
  def page(s,v):
   if not len(s):return float('-inf'),0.,None
   m=float(s.max());w=np.exp(s-m);mass=float(w.sum());return m,mass,(w@v/mass).astype(np.float32)
  m0,z0,x=page(score0,v0);m1,z1,z=page(score1,v1);a,b=weights(m0,z0,m1,z1)
  xt=None if x is None else torch.from_numpy(x).cuda();zt=None if z is None else torch.from_numpy(z).cuda()
  y,kind=d.merge_pages(m0,z0,xt,m1,z1,zt);dispatch[kind]=dispatch.get(kind,0)+1
  expected=z.copy() if a is None else x.copy() if b is None else np.float32(np.float32(x*a)+np.float32(z*b))
  actual=exact_output(y,expected)
  score=np.r_[score0,score1];v=np.concatenate((v0,v1));w=np.exp(score-score.max());ref=w@v/w.sum()
  err=float(np.max(np.abs(actual.astype(np.float64)-ref)));assert np.allclose(actual,ref,atol=2e-6,rtol=2e-6)
  maxerr=max(maxerr,err);words+=width;rows.append({'case':i,'left_tokens':n0,'right_tokens':n1,'width':width,'dispatch':kind,'bit_exact_cpu_page_mix':True,'max_abs_full_attention_error':err})
 reject=[];one=torch.ones(4,device='cuda')
 for name,args in [('both_empty',(0.,0.,None,0.,0.,None)),('negative_mass',(0.,-1.,one,0.,1.,one)),('nan_valid_max',(float('nan'),1.,one,0.,1.,one)),('infinite_mass',(0.,float('inf'),one,0.,1.,one)),('missing_storage',(0.,1.,None,0.,1.,one))]:
  try:d.merge_pages(*args)
  except ValueError:reject.append(name)
  else:raise AssertionError(name)
 y,kind=d.merge_pages(float('nan'),0.,None,0.,1.,one);assert kind=='copy_right' and torch.equal(y,one)
 y,kind=d.merge_pages(0.,1.,one,float('nan'),0.,None);assert kind=='copy_left' and torch.equal(y,one)
 return {'cases':len(rows),'output_values':words,'dispatch':dispatch,'max_abs_full_attention_error':maxerr,'records':rows,'invalid_page_metadata_rejected':reject,'empty_invalid_storage_never_read':True,'scope':'Physical normalized-page merge using synthetic page states and independent concatenated FP64 attention oracle; no LastKV model/serving integration or full softmax GPU kernel.'}

def time_graph(fn):
 side=torch.cuda.Stream();side.wait_stream(torch.cuda.current_stream())
 with torch.cuda.stream(side):
  for _ in range(16):fn()
 torch.cuda.current_stream().wait_stream(side);torch.cuda.synchronize()
 g=torch.cuda.CUDAGraph()
 with torch.cuda.graph(g,stream=side):
  for _ in range(16):fn()
 for _ in range(3):g.replay()
 torch.cuda.synchronize();times=[]
 for _ in range(7):
  a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True);a.record()
  for _ in range(4):g.replay()
  b.record();b.synchronize();times.append(a.elapsed_time(b)*1000/64)
 del g
 start=time.perf_counter()
 for _ in range(200):fn()
 torch.cuda.synchronize()
 return {'device_us_median':statistics.median(times),'device_us_trials':times,'host_plus_device_us':(time.perf_counter()-start)*1e6/200}

def benchmark(d):
 rows=[];a,b=.3125,.6875
 for n in [128,4096,65536,1048576]:
  gen=torch.Generator(device='cuda').manual_seed(771+n);x=torch.randn(n,device='cuda',generator=gen);z=torch.randn(n,device='cuda',generator=gen);y=torch.empty_like(x)
  native=d.prepare(x,z,y,a,b)
  def eager():return x*a+z*b
  native();ref=eager();assert torch.equal(y.view(torch.int32),ref.view(torch.int32))
  funcs={'rattle_native_lastkv_mix':native,'pytorch_eager_separate_mix':eager}
  names=list(funcs);names=names[len(rows)%2:]+names[:len(rows)%2]
  row={'n':n,'a':a,'b':b,'all_arms_correctness_eligible':True,'times':{name:time_graph(funcs[name]) for name in names}}
  rows.append(row);print(json.dumps({'benchmark':row}),flush=True)
 names=list(rows[0]['times']);gm={name:math.exp(sum(math.log(row['times'][name]['device_us_median']) for row in rows)/len(rows)) for name in names};best=min(gm.values())
 ranking=[{'rank':i+1,'name':name,'combined_index':100*best/gm[name]} for i,name in enumerate(sorted(names,key=lambda name:gm[name]))]
 return {'sizes':rows,'combined_ranking':ranking,'index_definition':'Correctness-eligible arms only; 100 times fastest geometric-mean median device time divided by candidate geometric-mean median device time across four equally weighted sizes. Fastest=100.','scope':'Same-input FP32 weighted-mix microbenchmark with common scalar coefficients; eager Torch is three separate arithmetic operations. Not fused compiled CUDA, per-head varying coefficients, full attention, model quality, or training/serving throughput.'}

def main():
 torch.set_num_threads(1);d=Driver()
 r={'timestamp_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'device':torch.cuda.get_device_name(),'capability':list(torch.cuda.get_device_capability()),'torch_version':torch.__version__,'cuda_version':torch.version.cuda,'emitter_sha256':d.receipt['emitter_sha256'],'source_sha256':d.receipt['source_sha256'],'loaded_cubin_sha256':d.hashes,'harness_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
 r['correctness']=correctness(d);r['attention']=attention(d)
 (O/'gpu_results.json').write_text(json.dumps(r,indent=2)+'\n')
 print(json.dumps({'correctness_cases':r['correctness']['cases'],'correctness_values':r['correctness']['values'],'attention_cases':r['attention']['cases'],'attention_dispatch':r['attention']['dispatch']}),flush=True)
 r['performance']=benchmark(d)
 dis=subprocess.run(['/usr/local/cuda/bin/nvdisasm','-c',str(O/'mode4.cubin')],text=True,capture_output=True)
 assert dis.returncode==0 and 'FMUL' in dis.stdout and 'FADD' in dis.stdout and 'FFMA' not in dis.stdout and '.FTZ' not in dis.stdout
 (O/'mode4.nvdisasm.txt').write_text(dis.stdout+dis.stderr)
 r['native_disassembly_passed']=True
 (O/'gpu_results.json').write_text(json.dumps(r,indent=2)+'\n')
 print(json.dumps({'combined_ranking':r['performance']['combined_ranking'],'result':str(O/'gpu_results.json')},indent=2),flush=True)

if __name__=='__main__':main()
