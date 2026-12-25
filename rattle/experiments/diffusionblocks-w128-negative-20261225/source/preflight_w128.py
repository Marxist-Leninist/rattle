import torch,torch.nn.functional as F, json, pathlib,random,time,hashlib,gc,math
import native_v2 as native
import train_k32_v2 as tr
from model_v2 import ModelV2
assert torch.cuda.is_available(); free,total=torch.cuda.mem_get_info(); assert total==3895132160 and free>=3*1024**3
torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
torch.manual_seed(6201);native.load('db_kernels_v2.ptx');data=tr.read_data()
# Native tiled QKV parity versus direct PyTorch matmul; preserve one weight.
linear=native.Linear(128,384).cuda();x=torch.randn((2,64,128),device='cuda',requires_grad=True);g=torch.randn((2,64,384),device='cuda');y=linear(x);yr=F.linear(x,linear.weight);dx,dw=torch.autograd.grad(y,(x,linear.weight),g,retain_graph=True);dxr,dwr=torch.autograd.grad(yr,(x,linear.weight),g);torch.cuda.synchronize()
errs={'qkv_forward_max_abs':float((y-yr).detach().abs().max()),'qkv_dx_max_abs':float((dx-dxr).abs().max()),'qkv_dw_max_abs':float((dw-dwr).abs().max())};assert all(v<.0002 for v in errs.values()),errs
assert torch.allclose(y,yr,rtol=1e-3,atol=2e-4) and torch.allclose(dx,dxr,rtol=1e-3,atol=2e-4) and torch.allclose(dw,dwr,rtol=1e-3,atol=2e-4)
del linear,x,g,y,yr,dx,dw,dxr,dwr;gc.collect();torch.cuda.empty_cache()
rows=[]
for arm in ('standard','loop','diffusion_1pass_stable','diffusion_2pass_stable'):
 torch.cuda.reset_peak_memory_stats();m=ModelV2('standard' if arm=='standard' else 'diffusion',128,256,tr.T,32,6201).cuda();opt=torch.optim.AdamW(m.parameters(),lr=3e-4,weight_decay=.01);data_rng=random.Random(6312);noise=torch.Generator().manual_seed(6423);sg=torch.Generator().manual_seed(6534);x,y,_=tr.sample(data['train'],data_rng);x,y=x.cuda(),y.cuda();eps=torch.randn((tr.B,tr.T,128),generator=noise).cuda();sig=tr.sigma_draw(sg,tr.B).cuda();torch.cuda.synchronize();start=time.perf_counter();opt.zero_grad(set_to_none=True)
 if arm=='standard':loss=F.cross_entropy(tr.ar_forward(m,x).transpose(1,2),y,reduction="none").mean();loss.backward();lv=float(loss.detach())
 elif arm=='loop':loss=F.cross_entropy(tr.loop_forward(m,x,eps).transpose(1,2),y,reduction="none").mean();loss.backward();lv=float(loss.detach())
 elif arm=='diffusion_1pass_stable':loss=m.stable_diff_loss(x,y,sig,eps,snr_norm=True);loss.backward();lv=float(loss.detach())
 else:lv=m.detached_twopass_step(x,y,sig,eps,snr_norm=True,step_ratio=.5)
 gate,nsq,bad=tr.rattle_gpu_clip_and_gate(list(m.parameters()),1.);assert gate in (1,2) and bad==0 and math.isfinite(lv);opt.step();torch.cuda.synchronize();elapsed=time.perf_counter()-start;peak=torch.cuda.max_memory_allocated();assert peak<2.5*1024**3
 row={'arm':arm,'parameters':sum(p.numel() for p in m.parameters()),'one_step_s':elapsed,'peak_alloc_bytes':peak,'loss':lv,'gate':gate,'norm_sq':nsq};rows.append(row);print(json.dumps(row),flush=True)
 if arm=='standard':
  cp=pathlib.Path('preflight_standard.pt');torch.save({'model':m.state_dict(),'optimizer':opt.state_dict(),'width':128,'hidden':256,'depth':32,'step':1,'seed':6201},cp);saved=torch.load(cp,map_location='cpu',weights_only=True);assert all(torch.equal(v.cpu(),saved['model'][k]) for k,v in m.state_dict().items());assert len(saved['optimizer']['state'])==len(opt.state_dict()['state']);print('LOCAL_MODEL_OPTIMIZER_RESTORE_OK',cp.stat().st_size,hashlib.sha256(cp.read_bytes()).hexdigest(),flush=True)
 del m,opt,x,y,eps,sig;gc.collect();torch.cuda.empty_cache()
result={'parity':errs,'rows':rows,'device':torch.cuda.get_device_name(0),'cuda_workspace':__import__('os').environ.get('CUBLAS_WORKSPACE_CONFIG'),'dataset':{k:v[2] for k,v in data.items()},'no_nonfinite':True}
pathlib.Path('preflight.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n');print('W128_PREFLIGHT_PASS',flush=True)
