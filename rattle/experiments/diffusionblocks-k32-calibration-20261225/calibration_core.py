"""Frozen document-level finite-mixture temperature calibration (CPU only)."""
import math,json,hashlib,random
import numpy as np
TAUS=np.array([.5,.75,1.,1.25,1.5,2.,2.5,3.,4.,5.,6.],dtype=np.float64)
# All candidates predeclared; None is raw τ=1, maximal shrink.
PENALTIES=(0.,0.01,0.05,0.2,1.0,None)
def lse(x,axis):
 m=np.max(x,axis=axis,keepdims=True)
 return np.squeeze(m+np.log(np.sum(np.exp(x-m),axis=axis,keepdims=True)),axis=axis)
def document_nll(logits,y,tau,m):
 # logits M, windows, T,V; y windows,T. Fit exact categorical finite mixture.
 z=np.asarray(logits[:m],dtype=np.float64)/tau
 if not np.isfinite(z).all() or not 1<=m<=len(logits):raise ValueError('finite valid draws required')
 lp=z-lse(z,-1)[...,None]
 ys=np.broadcast_to(y,(m,*y.shape))[...,None]
 target=np.take_along_axis(lp,ys,axis=-1)[...,0]
 return float(-np.mean(lse(target,0)-math.log(m)))
def choose_tau(losses,penalty):
 # shape docs × τ; objective document-equal unpenalized NLL + logτ² penalty.
 if penalty is None:return int(np.where(TAUS==1)[0][0])
 obj=losses.mean(0)+penalty*np.log(TAUS)**2
 return min(range(len(TAUS)),key=lambda i:(float(obj[i]),abs(math.log(float(TAUS[i]))),i))
def calibration_cv(losses,docs,folds=4):
 losses=np.asarray(losses,dtype=np.float64)
 if losses.shape!=(len(docs),len(TAUS)) or len(set(docs))!=len(docs) or len(docs)<folds*3 or not np.isfinite(losses).all():raise ValueError('calibration schema or support')
 # deterministic document hash order, no window-level split
 order=sorted(range(len(docs)),key=lambda i:hashlib.sha256(('K32-CAL-FOLD-v1:'+docs[i]).encode()).hexdigest())
 assigned=np.empty(len(docs),dtype=np.int64)
 for j,i in enumerate(order):assigned[i]=j%folds
 cv=[];held=np.empty((len(PENALTIES),len(docs)))
 for a,penalty in enumerate(PENALTIES):
  fitted=[]
  for fold in range(folds):
   tr=assigned!=fold;va=~tr
   i=choose_tau(losses[tr],penalty);fitted.append(float(TAUS[i]));held[a,va]=losses[va,i]
  cv.append({'penalty':penalty,'heldout_mean_nll':float(held[a].mean()),'fold_taus':fitted})
 # Paired one-SE preference for strongest shrink whose difference from
 # best out-of-fold risk is within its document-level SE. All validation-only.
 best=int(np.argmin(held.mean(1))); eligible=[]
 for i,penalty in enumerate(PENALTIES):
  delta=held[i]-held[best];se=float(np.std(delta,ddof=1)/math.sqrt(len(docs)))
  cv[i].update({'difference_to_best':float(delta.mean()),'paired_se':se,'within_1se':bool(delta.mean()<=se+1e-12)})
  if cv[i]['within_1se']:eligible.append(i)
 selected=max(eligible);pen=PENALTIES[selected];tau=float(TAUS[choose_tau(losses,pen)])
 return {'tau':tau,'lambda':pen,'selected_index':selected,'best_cv_index':best,'cv':cv,'fold_sizes':[int((assigned==i).sum()) for i in range(folds)],'doc_fold_sha256':hashlib.sha256(json.dumps(sorted(zip(docs,map(int,assigned))),separators=(',',':')).encode()).hexdigest()}
def paired_ci(a,b,seed=445,nboot=2000):
 x=np.asarray(a)-np.asarray(b)
 if x.ndim!=1 or len(x)<3 or not np.isfinite(x).all():raise ValueError('paired per-document support')
 rng=np.random.default_rng(seed);idx=rng.integers(0,len(x),(nboot,len(x)));boot=x[idx].mean(1)
 return {'delta_nll_nats':float(x.mean()),'delta_bpb':float(x.mean()/math.log(2)),'ci95_nll_nats':[float(v) for v in np.quantile(boot,[.025,.975])],'n_documents':len(x),'bootstrap_replicates':nboot}
def history_docs(raw,docs,seed,windows,t=32,batch=2):
 # Match exact peer sample: choose a document, then offset using same RNG.
 r=random.Random(seed);out=[]
 for _ in range(windows):
  start,n,h=docs[r.randrange(len(docs))];p=start+r.randrange(n-t);out.append((p,h))
 return out
def new_document_windows(docs,excluded,seed,windows=2,t=32):
 # Prespecified two disjoint windows per eligible document; all docs retained.
 result=[]
 for start,n,h in docs:
  if h in excluded:continue
  r=random.Random(seed+int(h[:16],16));offsets=[]
  for _ in range(windows):
   for attempt in range(200):
    p=start+r.randrange(n-t)
    if all(abs(p-q)>t for q in offsets):offsets.append(p);break
   else:raise ValueError('unable to find nonoverlapping windows')
  result.append((h,offsets))
 return result
