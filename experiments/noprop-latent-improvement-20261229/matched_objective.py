"""Learned pair-composition routing diagnostic. No S3 lookup during inference.
Not a general Transformer: a shared neural binary operator over an adjacent tree.
All arms have identical learned parameters and same all-node supervision except
final-only comparator. Local teacher/mixed/on-policy variants stop gradients across levels.
"""
import os
os.environ.update(OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
import numpy as np,time,json,math,hashlib,pathlib,argparse
from experiment import data,TAB,SEEDS
ARMS=("bptt_all_mse","local_onpolicy")
B=64;D=32;E=np.eye(6,dtype=np.float32)
def soft(x):
 y=np.exp(x-x.max(-1,keepdims=True));return y/y.sum(-1,keepdims=True)
def pair(a,b,p):
 # Trainable nonlinear pair-composer. Tensor outer features, no lookup.
 outer=(a[..., :,None]*b[...,None,:]).reshape(a.shape[:-1]+(36,))
 x=np.concatenate((a,b,outer),-1);h=np.tanh(x@p["W"]+p["c"]);pr=soft(h@p["U"]+p["d"])
 return pr,(a,b,x,h)
def back(g,c,p,gr):
 a,b,x,h=c;gr["U"]+=h.reshape(-1,D).T@g.reshape(-1,6);gr["d"]+=g.reshape(-1,6).sum(0)
 dh=(g@p["U"].T)*(1-h*h);gr["W"]+=x.reshape(-1,48).T@dh.reshape(-1,D);gr["c"]+=dh.reshape(-1,D).sum(0)
 gx=dh@p["W"].T;go=gx[...,12:].reshape(a.shape[:-1]+(6,6))
 return gx[...,:6]+(go*b[...,None,:]).sum(-1),gx[...,6:12]+(go*a[..., :,None]).sum(-2)
def leaves(x):
 # BOS and QUERY stripped; pad with neutral element (ID0). No target is read.
 t=x[:,1:11]; xs=np.zeros((len(x),16),np.int64);xs[:,:10]=np.where(t<6,t,0);return xs
def targets(ids):
 # Training only, fixed group oracle computes local products.
 ys=[ids]
 while ys[-1].shape[1]>1:ys.append(TAB[ys[-1][:,::2],ys[-1][:,1::2]])
 return ys
def init(seed):
 r=np.random.default_rng(seed)
 return {"W":(r.normal(size=(48,D))/math.sqrt(48)).astype(np.float32),"c":np.zeros(D,np.float32),"U":(r.normal(size=(D,6))/math.sqrt(D)).astype(np.float32),"d":np.zeros(6,np.float32)}
def infer(p,ids):
 s=E[ids]
 while s.shape[1]>1:s=pair(s[:,::2],s[:,1::2],p)[0]
 return s[:,0]
def grad(p,ids,mode,r):
 ys=targets(ids);s=E[ids];tapes=[];prs=[];gr={k:np.zeros_like(v) for k,v in p.items()}
 for j in range(4):
  if mode=="local_teacher":s=E[ys[j]]
  elif mode=="local_mix" and j:
   teacher=r.random((len(ids),s.shape[1],1))<.5;s=np.where(teacher,E[ys[j]],s)
  s,c=pair(s[:,::2],s[:,1::2],p);tapes.append(c);prs.append(s)
 gh=None;loss=0.
 for j in reversed(range(4)):
  pr=prs[j];y=E[ys[j+1]];err=pr-y
  w=(1 if j==3 else (0 if mode=="bptt_final" else 1/3))/(pr.shape[0]*pr.shape[1])
  g=w*err;loss+=-w*np.log((pr*y).sum(-1)+1e-30).sum()
  if mode.startswith("local") or mode=="bptt_all_mse":
   # Both arms use identical CE+MSE node supervision.
   g+=.25*w*2*pr*(err-(pr*err).sum(-1,keepdims=True))
   loss+=.25*w*(err*err).sum()
  if mode.startswith("bptt") and gh is not None:g+=pr*(gh-(gh*pr).sum(-1,keepdims=True))
  a,b=back(g,tapes[j],p,gr)
  if mode.startswith("bptt"):
   gh=np.empty((a.shape[0],2*a.shape[1],6),np.float32);gh[:,::2]=a;gh[:,1::2]=b
 return loss,gr
def eval(p,x,y,pairs=False):
 pr=infer(p,leaves(x));lab=y[:,-1];pred=pr.argmax(-1);ok=pred==lab
 o={"acc":float(ok.mean()),"nll":float(-np.log(pr[np.arange(len(lab)),lab]+1e-30).mean()),"correct":int(ok.sum()),"n":len(lab)}
 if pairs:o["pair_acc"]=float((ok[::2]&ok[1::2]).mean())
 return o
def run(seed,mode,tr,ev,sbudget,root):
 p=init(seed);r=np.random.default_rng(seed+1300);mix=np.random.default_rng(seed+1700)
 m={k:np.zeros_like(v) for k,v in p.items()};v={k:np.zeros_like(w) for k,w in p.items()}
 sec=0.;steps=0;start=time.perf_counter();reached=None;curve=[];next_eval=.05
 while sec<sbudget:
  t=time.perf_counter();ix=r.integers(len(tr[0]),size=B);loss,g=grad(p,leaves(tr[0][ix]),mode,mix);steps+=1
  for k in p:
   m[k]*=.9;m[k]+=.1*g[k];v[k]*=.99;v[k]+=.01*g[k]*g[k];p[k]-=.007*(m[k]/(1-.9**steps))/(np.sqrt(v[k]/(1-.99**steps))+1e-8)
  sec+=time.perf_counter()-t;assert np.isfinite(loss)
  if sec>=next_eval:
   a=eval(p,*ev["dev"][:2]);curve.append({"seconds":sec,"step":steps,**a})
   if reached is None and a["acc"]>=.99:reached=sec
   next_eval+=.05
 result={k:eval(p,*e[:2],k=="pairs") for k,e in ev.items() if k!="dev"}
 ck=root/f"tree-{mode}-{seed}.npz";np.savez(ck,**p)
 p2=dict(np.load(ck,allow_pickle=False));assert all(eval(p2,*e[:2],k=="pairs")==result[k] for k,e in ev.items() if k!="dev")
 return {"arm":mode,"seed":seed,"params":sum(w.size for w in p.values()),"steps":steps,"training_seconds":sec,"inclusive_seconds":time.perf_counter()-start,"time_to_dev99":reached,"curve":curve,"result":result,"reload":True,"sha256":hashlib.sha256(ck.read_bytes()).hexdigest()}
def main():
 a=argparse.ArgumentParser();a.add_argument("--seconds",type=float,default=4.);a.add_argument("--output",type=pathlib.Path);o=a.parse_args();o.output.mkdir(exist_ok=False)
 tr,ev,unique,held=data()
 # Exhaustively verify padding convention (output oracle matches labels); infer() never uses TAB.
 for x,y,_ in (tr,*ev.values()):assert np.array_equal(targets(leaves(x))[-1][:,0],y[:,-1])
 print(json.dumps({"mode":"diagnostic_learned_tree","arithmetic_oracle_training_only":True,"train_unique":unique,"heldout":held,"seconds":o.seconds,"note":"separate learned pair-composer (not Transformer), same architecture, local labels and routing supplied at training; learned weights only during inference"}),flush=True)
 for i,seed in enumerate(SEEDS):
  for arm in ARMS[i%len(ARMS):]+ARMS[:i%len(ARMS)]:print(json.dumps(run(seed,arm,tr,ev,o.seconds,o.output)),flush=True)
if __name__=="__main__":main()

