"""Small NumPy recurrent-flow Transformer, S3 word product.
Independent CPU ablation, not the 1.14M peer Jetson architecture or Rattle native.
All arms same architecture, init, training data; paired prefix treatment/BPTT control.
"""
import os
os.environ.update(OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
import numpy as np, itertools, time, json, argparse, pathlib, hashlib, math
PERMS=list(itertools.permutations(range(3)))
TAB=np.array([[PERMS.index(tuple(a[b[k]] for k in range(3))) for b in PERMS] for a in PERMS],dtype=np.int64)
D=32; T=12; B=32; K=4; SEEDS=(42,137,211); ARMS=("bptt_final","latent_final","bptt_prefix","latent_prefix","latent_replay_prefix")
def softmax(x):
 z=np.exp(x-x.max(-1,keepdims=True));return z/z.sum(-1,keepdims=True)
def norm(x):
 a=x-x.mean(-1,keepdims=True);s=1/np.sqrt((a*a).mean(-1,keepdims=True)+1e-5);return a*s,s
def nb(g,y,s):return s*(g-g.mean(-1,keepdims=True)-y*(g*y).mean(-1,keepdims=True))
def mg(a,g):return a.reshape(-1,a.shape[-1]).T@g.reshape(-1,g.shape[-1])
def pos(n,d,dt):
 q=np.arange(n)[:,None]/(10000**(np.arange(0,d,2)[None,:]/d));p=np.empty((n,d));p[:,::2]=np.sin(q);p[:,1::2]=np.cos(q);return (.2*p).astype(dt)
def encode(words):
 x=np.full((len(words),T),7,np.int64);y=np.zeros((len(words),T),np.int64);m=np.zeros((len(words),T),np.float32)
 x[:,0]=6;x[:,-1]=8
 for j,w in enumerate(words):
  x[j,1:1+len(w)]=w;a=0
  for k,v in enumerate(w):a=TAB[a,v];y[j,k+1]=a;m[j,k+1]=1
  y[j,-1]=a
 return x,y,m
def data():
 rng=np.random.default_rng(7712);held=set()
 def fresh(n,L,pair=False):
  words=[]
  while len(words)<n*(2 if pair else 1):
   w=tuple(rng.integers(6,size=L).tolist())
   if w in held:continue
   if pair:
    pos=int(rng.integers(L));v=list(w);v[pos]=(v[pos]+int(rng.integers(1,6)))%6;v=tuple(v)
    if v in held:continue
    held.update((w,v));words.extend((w,v))
   else:held.add(w);words.append(w)
  return encode(words)
 dev=fresh(384,8);te=fresh(768,8);ood=fresh(768,10);pair=fresh(512,8,True)
 assert np.all(pair[1][::2,-1]!=pair[1][1::2,-1])
 train=[];r=np.random.default_rng(998)
 while len(train)<30000:
  L=int(r.choice([2,4,6,8]));w=tuple(r.integers(6,size=L).tolist())
  if w not in held:train.append(w)
 assert not any(w in held for w in train)
 return encode(train),{"dev":dev,"ID":te,"long":ood,"pairs":pair},len(set(train)),len(held)
class Net:
 def __init__(self,seed,d=D,dtype=np.float32):
  self.d=d;self.dt=dtype;r=np.random.default_rng(seed)
  def n(s,a):return (r.standard_normal(s)*a).astype(dtype)
  self.p={"E":n((9,d),.25),"Q":n((d,d),d**-.5),"K":n((d,d),d**-.5),"V":n((d,d),d**-.5),"O":n((d,d),.5*d**-.5),"A":n((d,2*d),d**-.5),"B":n((2*d,d),.5*(2*d)**-.5),"head":n((d,6),d**-.5)}
 def base(self,x):return self.p["E"][x]+pos(x.shape[1],self.d,self.dt)[None]
 def core(self,b,z,t,save=False):
  p=self.p;raw=b+z;raw=raw.copy();raw[:,:,0]+=t[:,None]*.5;raw[:,:,1]+=np.sin(t*np.pi)[:,None]*.25
  a,iv=norm(raw);q=a@p["Q"];k=a@p["K"];v=a@p["V"];s=q@k.transpose(0,2,1)*self.d**-.5
  s[:,np.triu(np.ones(s.shape[1:],bool),1)]=-1e9;s=softmax(s);u=s@v
  w=raw+u@p["O"];f,fi=norm(w);pre=f@p["A"];m=np.maximum(pre,0);vel=u@p["O"]+m@p["B"]
  return vel,(a,iv,q,k,v,s,u,f,fi,pre,m) if save else None
 def back(self,g,c,gr):
  p=self.p;a,iv,q,k,v,s,u,f,fi,pre,m=c
  gr["B"]+=mg(m,g);ga=(g@p["B"].T)*(pre>0);gr["A"]+=mg(f,ga);gw=nb(ga@p["A"].T,f,fi)
  gu=(g+gw)@p["O"].T;gr["O"]+=mg(u,g+gw)
  da=gu@v.transpose(0,2,1);gv=s.transpose(0,2,1)@gu;ds=s*(da-(da*s).sum(-1,keepdims=True))*self.d**-.5
  gq=ds@k;gk=ds.transpose(0,2,1)@q
  for k0,gv0 in (("Q",gq),("K",gk),("V",gv)):gr[k0]+=mg(a,gv0)
  return gw+nb(gq@p["Q"].T+gk@p["K"].T+gv@p["V"].T,a,iv)
 def prepare(self,x,mode,r,step):
  b=self.base(x);n=len(x);zero=np.zeros_like(b);t0=np.zeros(n,self.dt)
  if mode.startswith("bptt"):return None
  # Nominal two half-step self-teacher, target-independent.
  z=zero.copy()
  for k in range(2):z+=.5*self.core(b,z,np.full(n,k/2,self.dt))[0]
  teacher=z.copy();rms=max(.1,float(np.sqrt((z*z).mean())))
  if mode=="latent_replay_prefix":
   # Half the updates see a state exactly on the deterministic inference path.
   # Other half is the same teacher-flow arm, preserving FM supervision.
   if step%2==0:
    k=int(r.integers(4));z=zero.copy()
    for j in range(k):z+=.25*self.core(b,z,np.full(n,j/4,self.dt))[0]
    t=np.full(n,k/4,self.dt);vt=(teacher-z)/np.maximum(1-t[:,None,None],.25)
    return z,t,vt,rms,2+k
  t=(1/(1+np.exp(-r.normal(-.2,1,n)))).astype(self.dt);t[r.random(n)<.25]=0
  tv=t[:,None,None];z0=(.2*rms*r.normal(size=b.shape)).astype(self.dt)
  z=tv*teacher+(1-tv)*z0
  return z,t,teacher-z0,rms,2
 def lossgrad(self,x,y,mask,mode,payload):
  p=self.p;b=self.base(x);n=len(x);z=np.zeros_like(b);cs=[];gr={k:np.zeros_like(v) for k,v in p.items()}
  if mode.startswith("bptt"):
   for j in range(K):
    v,c=self.core(b,z,np.full(n,j/K,self.dt),True);z+=v/K;cs.append(c)
   fc=K;bc=K
  else:
   zin,t,vt,rms,det=payload;v,c=self.core(b,zin,t,True);dt=(1-t[:,None,None]);z=zin+dt*v;cs=[c];fc=det+1;bc=1
  out,oi=norm(b+z);prob=softmax(out@p["head"]);target=np.eye(6,dtype=self.dt)[y]
  wt=np.zeros(y.shape,self.dt);wt[:,-1]=1/n
  if mode.endswith("prefix"):wt+=.5*mask/np.maximum(mask.sum(),1)
  ce=-float(np.sum(wt*np.log((prob*target).sum(-1)+1e-30)));g=wt[:,:,None]*(prob-target)
  gr["head"]=mg(out,g);gh=nb(g@p["head"].T,out,oi);gb=gh.copy()
  if mode.startswith("bptt"):
   for c in reversed(cs):
    dv=self.back(gh/K,c,gr);gh=gh+dv;gb+=dv
   loss=ce
  else:
   err=v-vt;fm=float((err*err).mean())/(rms*rms)
   dv=gh*dt+(.5/(rms*rms*err.size))*err
   gb+=self.back(dv,cs[0],gr);loss=ce+.25*fm
  np.add.at(gr["E"],x,gb)
  return loss,gr,fc,bc
 def predict(self,x,k=4):
  b=self.base(x);z=np.zeros_like(b)
  for j in range(k):z+=self.core(b,z,np.full(len(x),j/k,self.dt))[0]/k
  return softmax(norm(b+z)[0]@self.p["head"])[:,-1]
def evaluate(net,ds,k=4,pair=False):
 x,y,_=ds;y=y[:,-1];p=np.concatenate([net.predict(x[i:i+128],k) for i in range(0,len(x),128)]);pred=p.argmax(-1);ok=pred==y
 r={"n":len(y),"correct":int(ok.sum()),"acc":float(ok.mean()),"nll":float(-np.log(p[np.arange(len(y)),y]+1e-30).mean())}
 if pair:r.update(pair_n=len(y)//2,pair_correct=int((ok[::2]&ok[1::2]).sum()),pair_acc=float((ok[::2]&ok[1::2]).mean()),changed=float((pred[::2]!=pred[1::2]).mean()))
 return r
def check():
 x,y,m=encode([(1,2,3,4),(5,4,3,2)]);r=np.random.default_rng(9);results={}
 for mode in ARMS:
  net=Net(3,16,np.float64);payload=net.prepare(x,mode,r,2);l,g,_,_=net.lossgrad(x,y,m,mode,payload);e=[]
  for key,w in net.p.items():
   for _ in range(3):
    idx=tuple(r.integers(d) for d in w.shape);old=w[idx];w[idx]=old+1e-5;a=net.lossgrad(x,y,m,mode,payload)[0];w[idx]=old-1e-5;b=net.lossgrad(x,y,m,mode,payload)[0];w[idx]=old;e.append(abs((a-b)/2e-5-g[key][idx]))
  assert max(e)<2e-6,(mode,max(e));results[mode]={"n":len(e),"max_abs_error":max(e)}
  # Causal core prefix invariant with changed later tokens, no labels in inference.
  z=np.zeros_like(net.base(x));x2=x.copy();x2[:,7:]=6;ta=np.zeros(len(x),net.dt);a=net.core(net.base(x),z,ta)[0];b=net.core(net.base(x2),z,ta)[0];assert np.array_equal(a[:,:7],b[:,:7])
 return results
def train(seed,mode,ds,evals,seconds,output):
 net=Net(seed);rng=np.random.default_rng(seed+900);nr=np.random.default_rng(seed+1200);p=net.p;mom={k:np.zeros_like(v) for k,v in p.items()};vv={k:np.zeros_like(v) for k,v in p.items()}
 elapsed=0.;step=fc=bc=0;curves=[]
 # Fixed time-based schedule, measured training only; eval outside timer for all arms.
 milestones=[seconds/2,seconds];j=0
 while j<len(milestones):
  t=time.perf_counter();ix=rng.integers(len(ds[0]),size=B);x,y,m=(a[ix] for a in ds);payload=net.prepare(x,mode,nr,step);loss,g,f,b=net.lossgrad(x,y,m,mode,payload);step+=1;fc+=f*B;bc+=b*B
  scale=min(1.,1/(math.sqrt(sum(float((a*a).sum()) for a in g.values()))+1e-12))
  lr=.0025*(.15+.85*(1+math.cos(math.pi*min(elapsed/seconds,1.)))/2)
  for k in p:
   a=g[k]*scale;mom[k]*=.9;mom[k]+=.1*a;vv[k]*=.95;vv[k]+=.05*a*a;p[k]-=lr*(mom[k]/(1-.9**step))/(np.sqrt(vv[k]/(1-.95**step))+1e-8)
  elapsed+=time.perf_counter()-t
  assert np.isfinite(loss)
  if elapsed>=milestones[j]:
   curves.append({"target_seconds":milestones[j],"actual_seconds":elapsed,"steps":step,"fwd_examples":fc,"bwd_examples":bc,"dev_K4":evaluate(net,evals["dev"])})
   j+=1
 out={k:{str(q):evaluate(net,e,k=q,pair=k=="pairs") for q in (1,4,8)} for k,e in evals.items() if k!="dev"}
 ck=output/f"{mode}-{seed}.npz";np.savez(ck,**p)
 fresh=Net(seed)
 with np.load(ck,allow_pickle=False) as a:
  for k in p:fresh.p[k]=a[k].copy()
 for k,e in evals.items():
  if k!="dev":assert evaluate(fresh,e,4,k=="pairs")==out[k]["4"]
 return {"arm":mode,"seed":seed,"params":sum(a.size for a in p.values()),"steps":step,"train_s":elapsed,"fwd_examples":fc,"bwd_examples":bc,"curve":curves,"eval":out,"checkpoint":ck.name,"sha256":hashlib.sha256(ck.read_bytes()).hexdigest(),"reload_metrics_exact":True}
def main():
 ap=argparse.ArgumentParser();ap.add_argument("--seconds",type=float,default=12);ap.add_argument("--output",type=pathlib.Path,default=pathlib.Path("."));a=ap.parse_args();a.output.mkdir(exist_ok=True)
 ds,evals,n,hold=data();print(json.dumps({"gradient":check(),"unique_train_words":n,"heldout_words":hold,"seconds":a.seconds,"seed":SEEDS,"arms":ARMS,"note":"CPU independent architecture; same frozen S3 corpus; prefix label auxiliary weight 0.5; no target input during infer; eval outside budget; checkpoints exact reload"}),flush=True)
 for i,seed in enumerate(SEEDS):
  for mode in ARMS[i:]+ARMS[:i]:print(json.dumps(train(seed,mode,ds,evals,a.seconds,a.output)),flush=True)
if __name__=="__main__":main()

