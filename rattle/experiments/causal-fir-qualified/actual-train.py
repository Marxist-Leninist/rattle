import numpy as np, hashlib,json,time,sys,os,resource,math,re
from pathlib import Path
from pydoc_data.topics import topics
from collections import defaultdict
W,T,B,V=128,64,8,256
F=np.float32; sha=lambda b:hashlib.sha256(b).hexdigest(); rng=np.random.default_rng(20261224)
std=Path(sys.base_prefix)/'lib'/('python%d.%d'%sys.version_info[:2]); docs=Path('/usr/share/doc')
raw={'source':[(str(p),p.read_bytes()[:8192]) for p in sorted(std.rglob('*.py'))[-1200:] if p.is_file() and p.stat().st_size<1000000], 'license':[(str(p),p.read_bytes()[:8192]) for p in sorted(docs.glob('*/copyright'))[-1200:] if p.is_file() and p.stat().st_size<1000000], 'documentation':[(k,v.encode()[:8192]) for k,v in sorted(topics.items(),reverse=True)]}
splits={};manifest={}
for dom,items in raw.items():
 seen=set();data=[];shingles=[]
 for n,b in items:
  b=re.sub(rb'\s+',b' ',b).strip()
  if len(b)<4096 or sha(b) in seen:continue
  sh=set(b[i:i+32] for i in range(0,min(4096,len(b))-31,32))
  if any(len(sh & q)/max(1,len(sh|q))>.4 for q in shingles):continue
  seen.add(sha(b));shingles.append(sh);data.append((sha(b),np.frombuffer(b,dtype=np.uint8).astype(np.int64)))
  if len(data)>=32:break
 assert len(data)>=15,(dom,len(data));data.sort(key=lambda p:p[0]);a=int(len(data)*.65);b=int(len(data)*.8)
 splits[dom]={'train':data[:a],'dev':data[a:b],'test':data[b:]};manifest[dom]={k:[{'sha256':h,'size':int(x.size)} for h,x in v] for k,v in splits[dom].items()}
assert len({x['sha256'] for d in manifest.values() for s in d.values() for x in s})==sum(len(s) for d in manifest.values() for s in d.values());mb=json.dumps(manifest,sort_keys=True).encode();Path('manifest.json').write_bytes(mb)
# Fixed finite causal FIR (not a recurrent state model); local triangular and broad linear decay.
i=np.arange(T)[:,None];j=np.arange(T)[None,:];dist=i-j;mask=dist>=0
L=np.maximum(8-dist,0)*mask; H=np.maximum(T-dist,0)*mask;L=(L/L.sum(1,keepdims=True)).astype(F);H=(H/H.sum(1,keepdims=True)).astype(F)
def init(seed):
 r=np.random.default_rng(seed);return {'E':(r.normal(0,.08,(V,W))).astype(F),**{k:(r.normal(0,1/math.sqrt(W),(W,W))).astype(F) for k in ('Q','K','V','O')},'Y':(r.normal(0,.05,(W,V))).astype(F),'bias':np.zeros(V,F)}
def batch(r,split='train'):
 out=[]
 for n in range(B):
  d=list(splits)[n%len(splits)];x=splits[d][split][r.integers(len(splits[d][split]))][1];i=r.integers(len(x)-T);out.append(x[i:i+T+1])
 return np.stack(out)
def soft(x):
 x=x-x.max(-1,keepdims=True);z=np.exp(x);return z/z.sum(-1,keepdims=True)
def forward(p,z,mode,grad=True,wrong=False):
 inp=z[:,:T].copy();tar=z[:,1:];
 if wrong:inp[:,:T//2]=inp[::-1,:T//2]
 x=p['E'][inp];q=x@p['Q'];k=x@p['K'];v=x@p['V'];sq=F(math.sqrt(W))
 if mode=='att':
  att=soft(np.where(mask,q@k.transpose(0,2,1)/sq,F(-1e9)));mix=att@v
 else:
  a=1/(1+np.exp(-q*k/sq));loc=L@v;far=H@v;mix=a*loc+(1-a)*far
 h=np.tanh(x+mix@p['O']);probs=soft(h@p['Y']+p['bias']);ii=np.arange(len(z))[:,None];jj=np.arange(T)[None,:];loss=-np.log(np.maximum(probs[ii,jj,tar],F(1e-12)))
 if not grad:return float(loss[:,T//2:].mean()/math.log(2))
 d=probs.copy();d[ii,jj,tar]-=1;d/=len(z)*T;flat=lambda x:x.reshape(-1,x.shape[-1]);gr={'Y':flat(h).T@flat(d),'bias':d.sum((0,1))};dh=(d@p['Y'].T)*(1-h*h);gr['O']=flat(mix).T@flat(dh);dm=dh@p['O'].T
 if mode=='att':
  da=dm@v.transpose(0,2,1);dv=att.transpose(0,2,1)@dm;ds=att*(da-(da*att).sum(-1,keepdims=True))/sq;dq=ds@k;dk=ds.transpose(0,2,1)@q
 else:
  dv=L.T@(dm*a)+H.T@(dm*(1-a));dg=dm*(loc-far)*a*(1-a)/sq;dq=dg*k;dk=dg*q
 dx=dh+dq@p['Q'].T+dk@p['K'].T+dv@p['V'].T
 for key,z in [('Q',dq),('K',dk),('V',dv)]:gr[key]=flat(x).T@flat(z)
 gr['E']=np.zeros_like(p['E']);np.add.at(gr['E'],inp.ravel(),flat(dx));return float(loss.mean()),gr
# make held-out batches independently, frozen by manifest and seed
validation={};
for dom in splits:
 r=np.random.default_rng(7877);vs=[]
 for h,x in splits[dom]['test']:
  for off in r.choice(len(x)-T,8,replace=False):vs.append(x[off:off+T+1])
 validation[dom]=np.stack(vs)
def evaluate(p,m):
 return {d:{'bpb':forward(p,z,m,False),'wrong_prefix_bpb':forward(p,z,m,False,True)} for d,z in validation.items()}
# Independent finite-difference test on full loss, both arms. calculate with grad path (no updates).
for mode in ('att','fir'):
 p=init(177);z=batch(np.random.default_rng(233))[:2];l,g=forward(p,z,mode);err=[]
 for k in p:
  ix=np.unravel_index(np.argmax(np.abs(g[k])),g[k].shape);v=p[k][ix];eps=.002;p[k][ix]=v+eps;a,_=forward(p,z,mode);p[k][ix]=v-eps;b,_=forward(p,z,mode);p[k][ix]=v;err.append(abs((a-b)/(2*eps)-float(g[k][ix])))
 assert max(err)<.0015,(mode,err);print('GRAD',mode,max(err),flush=True)
# three pairs alternated: identical seeds and data order, exact 384 updates and separate 30s training checkpoint.
for seed in (17801,17802,17803):
 for mode in (('att','fir') if seed%2 else ('fir','att')):
  p=init(seed);r=np.random.default_rng(seed+314);mom={k:np.zeros_like(v) for k,v in p.items()};var={k:np.zeros_like(v) for k,v in p.items()};elapsed=0.;step=0;snap={};curve=[]
  while step<384 or 'equal_time' not in snap:
   st=time.monotonic();z=batch(r);loss,g=forward(p,z,mode);step+=1
   for k,a in p.items():
    x=mom[k];y=var[k];x[:]=F(.9)*x+F(.1)*g[k];y[:]=F(.999)*y+F(.001)*g[k]*g[k];a[:]-=F(.003)*(x/F(1-.9**step))/(np.sqrt(y/F(1-.999**step))+F(1e-8))
   elapsed+=time.monotonic()-st;assert np.isfinite(loss) and step<20000
   if step%96==0:curve.append([step,loss])
   def rec():return dict(steps=step,target_bytes=step*B*T,train_seconds=elapsed,bytes_per_s=step*B*T/elapsed,quality=evaluate(p,mode),state_sha=sha(b''.join(a.tobytes() for a in p.values())))
   if step==384:snap['equal_tokens']=rec()
   if elapsed>=30 and 'equal_time' not in snap:snap['equal_time']=rec()
  row=dict(mode=mode,seed=seed,params=sum(a.size for a in p.values()),manifest_sha=sha(mb),snapshots=snap,curve=curve,process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);print(json.dumps(row),flush=True);open('results.ndjson','a').write(json.dumps(row)+'\n')
