import os,sys,hashlib,json,time,math,resource,re,ctypes as C
import numpy as np
from pathlib import Path
B,T,W,V=8,64,256,256
ROOT=Path.cwd()
def sha(b):return hashlib.sha256(b).hexdigest()
domains={'source':sorted(Path(sys.base_prefix).glob('lib/python3.*/**/*.py')),'license':sorted(Path('/usr/share/doc').glob('*/copyright')),'documentation':[]}
from pydoc_data.topics import topics
corpus={};manifest={}
for dom,files in domains.items():
 entries=[('python-pydoc:'+k,v.encode()) for k,v in sorted(topics.items())] if dom=='documentation' else [(str(f),f.read_bytes()[:8192]) for f in files[:1000] if f.is_file() and f.stat().st_size<=1024*1024]
 seen=set();items=[]
 for name,raw in entries:
  x=re.sub(rb'\s+',b' ',raw[:8192]).strip()
  if len(x)<4096 or sha(x) in seen:continue
  sh=set(x[i:i+32] for i in range(0,4096-32,32))
  if any(len(sh & q)/max(1,len(sh|q))>.55 for _,_,q in items):continue
  seen.add(sha(x));items.append((name,x,sh))
  if len(items)>=36:break
 assert len(items)>=12,(dom,len(items))
 items.sort(key=lambda v:sha(v[1]));a=int(len(items)*.65);b=int(len(items)*.8)
 sets={'train':items[:a],'dev':items[a:b],'test':items[b:]}
 corpus[dom]={k:[np.frombuffer(x,np.uint8).astype(np.int32) for _,x,_ in v] for k,v in sets.items()}
 manifest[dom]={k:[dict(sha=sha(x),size=len(x),name=name) for name,x,_ in v] for k,v in sets.items()}
manifest_bytes=json.dumps(manifest,sort_keys=True).encode()
if (ROOT/'corpus.json').exists():assert (ROOT/'corpus.json').read_bytes()==manifest_bytes
else:(ROOT/'corpus.json').write_bytes(manifest_bytes)
names=list(corpus)
def evset(split):
 rng=np.random.default_rng(8200);ev=[]
 for dom in names:
  for doc in corpus[dom][split]:
   starts=rng.integers(0,len(doc)-T-1,size=4)
   ev.append((dom,np.stack([doc[s:s+T+1] for s in starts])))
 return ev
def batch(r):
 out=[]
 for i in range(B):
  ds=corpus[names[i%len(names)]]['train'];doc=ds[r.integers(len(ds))];s=r.integers(len(doc)-T-1);out.append(doc[s:s+T+1])
 return np.stack(out)
MASK=np.triu(np.ones((T,T),bool),1)
def softmax(a):
 a=a-a.max(-1,keepdims=True);e=np.exp(a);return e/e.sum(-1,keepdims=True)
def init(seed):
 r=np.random.default_rng(seed)
 return {'E':r.normal(0,.10,(V,W)).astype(np.float32),**{n:r.normal(0,1/math.sqrt(W),(W,W)).astype(np.float32) for n in 'QKVO'},'Y':r.normal(0,1/math.sqrt(W),(W,V)).astype(np.float32),'bias':np.zeros(V,np.float32)}
def embedding_scatter_add(dst, ids, values):
 np.add.at(dst, ids, values)

def forward(p,a,grad=False):
 inp=a[:,:-1];target=a[:,1:];x=p['E'][inp];q=x@p['Q'];k=x@p['K'];v=x@p['V']
 z=(q@k.transpose(0,2,1))/math.sqrt(W);z[:,MASK]=-1e9;att=softmax(z);mix=att@v
 h=np.tanh(x+mix@p['O']);pred=softmax(h@p['Y']+p['bias']);ii=np.arange(len(a))[:,None];jj=np.arange(T)[None,:]
 loss=-np.log(np.maximum(pred[ii,jj,target],1e-12)).mean()
 if not grad:return float(loss/math.log(2))
 d=pred.copy();d[ii,jj,target]-=1;d/=len(a)*T;fl=lambda t:t.reshape(-1,t.shape[-1])
 gr={};gr['Y']=fl(h).T@fl(d);gr['bias']=d.sum((0,1));dh=(d@p['Y'].T)*(1-h*h);gr['O']=fl(mix).T@fl(dh);dm=dh@p['O'].T
 da=dm@v.transpose(0,2,1);dv=att.transpose(0,2,1)@dm;ds=att*(da-(da*att).sum(-1,keepdims=True))/math.sqrt(W);dq=ds@k;dk=ds.transpose(0,2,1)@q
 dx=dh+dq@p['Q'].T+dk@p['K'].T+dv@p['V'].T
 for key,t in [('Q',dq),('K',dk),('V',dv)]:gr[key]=fl(x).T@fl(t)
 gr['E']=np.zeros_like(p['E']);embedding_scatter_add(gr['E'],inp.ravel(),fl(dx))
 return float(loss),gr
def score(p,items):
 by={}
 for dom,a in items:by.setdefault(dom,[]).append(forward(p,a))
 return {k:float(np.mean(v)) for k,v in by.items()}
def lib(mode):
 if mode=='numpy':return None
 file,sym={'rattle':(os.environ.get('RATTLE_BIAS_LIBRARY',str(Path(__file__).resolve().parent/'runtime/librattle_adamw.so')),'rattle_adamw_fused'),'c':('/var/tmp/dot-rattle-adamw-register.g6X3zy/c-avx2.so','adamw_c')}[mode]
 expected={'rattle':'bb6460b3c0eb5b22e3fcfe6d4f72562ee84fa7f39f9a59c5cb4c373f6616b731','c':'8e0fe57107ad5ccf63f23fdb5dc03066e9ba9effbec930ea01c519805b2b2465'}[mode]
 assert sha(Path(file).read_bytes())==expected
 f=getattr(C.CDLL(file),sym);f.argtypes=[C.POINTER(C.c_float)]*4+[C.c_uint64]+[C.c_float]*7;f.restype=C.c_uint64;return f
def update(p,g,m,v,lr,t,f):
 for k,a in p.items():
  sc=np.float32([lr,.01 if k!='bias' else 0,.9,.999,1-.9**t,1-.999**t,1e-8]);l,d,b1,b2,c1,c2,e=sc;gk=np.ascontiguousarray(g[k],dtype=np.float32)
  x=m[k];y=v[k]
  if f is None:
   x[:]=b1*x+(np.float32(1)-b1)*gk;y[:]=b2*y+(np.float32(1)-b2)*(gk*gk);a[:]=a*(np.float32(1)-l*d)-l*(x/c1)/(np.sqrt(y/c2)+e)
  else:
   ap=lambda z:z.ctypes.data_as(C.POINTER(C.c_float))
   assert all(z.flags.c_contiguous and z.dtype==np.float32 for z in (a,gk,x,y))
   assert f(ap(a),ap(gk),ap(x),ap(y),a.size,*map(float,sc))==a.size
def hash_state(p,m,v):
 return sha(b''.join(x.tobytes() for group in (p,m,v) for x in group.values()))
def run(mode,seed,lr,steps,split):
 p=init(seed);m={k:np.zeros_like(x) for k,x in p.items()};v={k:np.zeros_like(x) for k,x in p.items()};rng=np.random.default_rng(seed+414);f=lib(mode);e=evset(split)
 # Gradient control on largest absolute coordinate in each parameter array.
 a=batch(np.random.default_rng(11))[:2];l,g=forward(p,a,True)
 for k in p:
  ix=np.unravel_index(int(np.argmax(np.abs(g[k]))),g[k].shape);prior=p[k][ix];eps=.002
  p[k][ix]=prior+eps;hi=forward(p,a)*math.log(2);p[k][ix]=prior-eps;lo=forward(p,a)*math.log(2);p[k][ix]=prior
  assert abs((hi-lo)/(2*eps)-float(g[k][ix]))<.0015,k
 train=opt=0.;snapshot={};final=None;t=0
 while t<steps or (split=='test' and 'equal_time' not in snapshot):
  start=time.perf_counter();a=batch(rng);loss,g=forward(p,a,True);t+=1;st=time.perf_counter();update(p,g,m,v,lr,t,f);end=time.perf_counter();train+=end-start;opt+=end-st
  assert np.isfinite(loss) and t<100000
  if t==8:
   state={**{'p_'+k:x for k,x in p.items()},**{'m_'+k:x for k,x in m.items()},**{'v_'+k:x for k,x in v.items()},'rng':np.array(json.dumps(rng.bit_generator.state))}
   dest=Path(f'ckpt-{mode}-{seed}-{lr}.npz');np.savez(dest,**state)
   with np.load(dest,allow_pickle=False) as z:
    assert all(np.array_equal(x,z[k]) for k,x in state.items());rng.bit_generator.state=json.loads(str(z['rng']))
   assert hash_state(p,m,v)==hash_state({k:state['p_'+k] for k in p},{k:state['m_'+k] for k in p},{k:state['v_'+k] for k in p})
  if t==steps:snapshot['equal_tokens']={'steps':t,'target_bytes':t*B*T,'train_seconds':train,'optimizer_seconds':opt,'loss':score(p,e),'state_sha':hash_state(p,m,v)}
  if split=='test' and train>=60 and 'equal_time' not in snapshot:snapshot['equal_time']={'steps':t,'target_bytes':t*B*T,'train_seconds':train,'optimizer_seconds':opt,'loss':score(p,e),'state_sha':hash_state(p,m,v)}
 return {'mode':mode,'seed':seed,'lr':lr,'split':split,'param_count':sum(x.size for x in p.values()),'state_bytes':sum(x.nbytes for x in [*m.values(),*v.values()]),'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'snapshots':snapshot,'corpus_sha':sha(manifest_bytes)}
if __name__=='__main__':
 mode,seed,lr,steps,split=sys.argv[1:]
 print(json.dumps(run(mode,int(seed),float(lr),int(steps),split)),flush=True)

