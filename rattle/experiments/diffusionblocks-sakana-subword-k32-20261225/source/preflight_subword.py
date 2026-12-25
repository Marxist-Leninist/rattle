"""Actual bounded GPU preflight before subword training; no test scoring."""
import pathlib,json,hashlib,time,os
import torch
import run_subword as S
P=pathlib.Path(__file__).resolve().parent
assert os.environ.get('CUBLAS_WORKSPACE_CONFIG')==':4096:8'
torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
assert torch.cuda.get_device_capability()==(7,5)
parity=S.setup_gpu()
expected={'rgpu_axpby_f32':'3487c71db563e7176b633321f8215b6144482b83177bdafe079727cefcbf1a2a','rgpu_mul_add_f32':'63ecca1350ee740c39e843e244c8059857d6bc6deda2c7d98ae78473d155c00f','rgpu_relu_axpby_f32':'22d8070f3e23d6d62d6f208bd8cfea8d418d69bbcb0639f6ff234e649ab6e970','rgpu_sqdiff_f32':'2960b9610a4597aa86b6821eaf84d4baa7e47974f4bed88e1f10753d1272aeb0'}
assert S.M.SASS_DRV.shas==expected
assert S.M.GEMM_DRV.cubin_sha256=='e29e6237b51b0ec174c657db9b8f901ff55e34142308266f36704bebe283b2f7'
data,lengths,manifest=S.read_data();device=torch.device('cuda');plan=S.choose(data['train'],99512,2)
x,y=S.batch(data['train'],plan,device);rows=[]
out=P/'preflight_subword';out.mkdir(exist_ok=False)
for arm in S.ARMS:
 torch.manual_seed(6201);m=S.build(arm,device);opt=torch.optim.AdamW(m.parameters(),lr=3e-4)
 torch.cuda.reset_peak_memory_stats();start=time.perf_counter();loss,norm=S.train_step(m,arm,x,y,0,opt);torch.cuda.synchronize()
 rec={'arm':arm,'step_s':time.perf_counter()-start,'loss':loss,'norm':norm,'params':sum(p.numel() for p in m.parameters()),'peak_bytes':torch.cuda.max_memory_allocated()}
 # Save full standard checkpoint once and load fresh CPU state; recovery offnode required before training.
 if arm=='standard':
  cp=out/'standard.pt';torch.save({'model':m.state_dict(),'optimizer':opt.state_dict(),'arm':arm,'seed':6201,'step':1},cp)
  state=torch.load(cp,map_location='cpu',weights_only=True)
  assert all(torch.equal(v.cpu(),state['model'][k]) for k,v in m.state_dict().items())
  rec['checkpoint_sha256']=S.sha(cp.read_bytes());rec['optimizer_entries']=len(state['optimizer']['state'])
 if S.isdiff(arm):
  cb=m.cb;assert cb.shape==(4096,128) and float((cb.square().mean(1)-1).abs().max())<1e-5
  with torch.no_grad():
   mask=m._mp(S.T,device)[0];assert torch.isneginf(mask).sum()>0
   z=torch.randn((*x.shape,128),device=device);j=9
   a=m.denoise_from_ctx(m.encode_ctx(x),z,2.);xx=x.clone();xx[:,j+1:]=(xx[:,j+1:]+1)%S.V;zz=z.clone();zz[:,j+1:]+=10
   b=m.denoise_from_ctx(m.encode_ctx(xx),zz,2.);err=float((a[:,:j+1]-b[:,:j+1]).abs().max())
   assert err<2e-5;rec['future_intervention_error']=err
 rows.append(rec);print(rec,flush=True);del m,opt
(out/'receipt.json').write_text(json.dumps({'rows':rows,'head_parity':parity,'device':torch.cuda.get_device_name(),'workspace':os.environ['CUBLAS_WORKSPACE_CONFIG'],'gpu_cc':torch.cuda.get_device_capability(),'source_sha256':S.sha((P/'run_subword.py').read_bytes()),'exact_cubins':expected,'gemm_sha256':S.M.GEMM_DRV.cubin_sha256,'no_test_scored':True},indent=2,sort_keys=True)+'\n')

