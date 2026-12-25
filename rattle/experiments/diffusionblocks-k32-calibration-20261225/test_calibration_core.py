import numpy as np,json,hashlib
from calibration_core import *
# Synthetic fixed models with positive logits distribution; no GPU, no real data.
r=np.random.default_rng(906);docs=[hashlib.sha256(str(i).encode()).hexdigest() for i in range(24)]
y=np.array([[0,1,2,0]],dtype=np.int64)
# Equal logits -> all temperatures equal; raw identity should win 1SE preference.
losses=[]
for _ in docs:
 z=np.zeros((8,1,4,3))
 losses.append([document_nll(z,y,t,8) for t in TAUS])
c=calibration_cv(losses,docs);assert c['tau']==1 and c['lambda'] is None
# Clear calibration signal identical across all docs should select nonraw τ=.75.
loss=np.array([[(np.log(t/.75))**2+0.3 for t in TAUS] for _ in docs])
c2=calibration_cv(loss,docs);assert c2['tau']==.75
# Exact arithmetic mixture not mean log, and common draw prefixes.
z=r.normal(size=(16,2,8,5));yy=r.integers(0,5,(2,8));assert document_nll(z,yy,1,16)>=0
assert document_nll(z,yy,1,1)==document_nll(z[:1],yy,1,1)
ci=paired_ci(np.ones(24)*2,np.ones(24));assert ci['delta_nll_nats']==1 and ci['ci95_nll_nats']==[1,1]
bad=0
for args in ((loss,docs[:-1]),(loss,docs[:-1]+[docs[0]]),(np.full_like(loss,np.nan),docs)):
 try:calibration_cv(*args)
 except ValueError:bad+=1
 else:raise AssertionError('invalid calibration accepted')
fake=[(i*10000,5000,h) for i,h in enumerate(docs)];hist=history_docs(None,fake,7711,16);excluded={h for _,h in hist};new=new_document_windows(fake,excluded,19931)
assert all(h not in excluded for h,_ in new) and all(abs(p[0]-p[1])>32 for h,p in new)
assert len(new)==len(docs)-len(excluded)
print(json.dumps({'raw_null_shrink':c['tau'],'strong_signal_tau':c2['tau'],'document_folds':c['fold_sizes'],'bad_inputs_rejected':bad,'paired_ci_exact_control':ci,'doc_exclusion_and_window_disjoint':True},indent=2,sort_keys=True))
