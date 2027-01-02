import json,random
from fractions import Fraction
import numpy as np
from precision_edit import *
rng=np.random.default_rng(700)
margins=np.array([.02,.015,.01]);minimum=margins-.00001
cases=0;max_protected=0.;max_target_error=0.;hash_matches=0;manual_ok=0;fails=0;screen_ok=0
for seed in range(40):
  d=128; A=rng.normal(size=(8,d)); T=rng.normal(size=(3,d)); C=rng.normal(size=(4,d))*.02
  row=rng.normal(size=d).astype("f4");delta=proposal(A,T,margins,.2)
  for step in (30100,30500):
    # Fresh weights/features re-observed rather than stale row replacement.
    if step==30500:
      row=(row+rng.normal(scale=.001,size=d)).astype("f4")
      T=T+rng.normal(scale=.005,size=T.shape);A=A+rng.normal(scale=.005,size=A.shape)
    p=proposal(A,T,margins,.2);p2=proposal(A,T,margins,.2)
    assert digest(p)==digest(p2);hash_matches+=1
    args=dict(bound=0.00001,heldout_bound=.02,max_norm=.2,step=step,expected_step=step,expected_sha=digest(row))
    c,receipt=certify(row,p,T,minimum,A,C,**args)
    c2,r2=certify(row,p2,T,minimum,A,C,**args);assert receipt["result_sha256"]==r2["result_sha256"]
    assert np.array_equal(c,c2)
    max_protected=max(max_protected,receipt["protected_max"])
    max_target_error=max(max_target_error,float(np.max(abs(T@(c.astype("f8")-row.astype("f8"))-margins))))
    cases+=1
    # KKT check: proposed delta orthogonal to nullspace of all constraints.
    G=np.vstack((A,T));U,S,V=np.linalg.svd(G,full_matrices=False);N=V[S>1e-9*S[0]]
    assert np.linalg.norm(p-(p@N.T)@N)<1e-9
    for bad in (dict(expected_step=step-1),dict(expected_sha="0"*64),dict(heldout_bound=0.0),dict(max_norm=0.0)):
      try:certify(row,p,T,minimum,A,C,**{**args,**bad})
      except Rejected:fails+=1
      else:raise AssertionError("accepted bad case")
# Single coordinate manual edit can be sufficient if feature geometry permits.
for j in range(16):
  d=16;T=np.zeros((1,d));T[0,j]=1;A=np.eye(d)[[i for i in range(d) if i!=j]];C=A.copy()
  w=np.zeros(d,dtype="f4");delta=manual_coordinate(T,[.25],j)
  c,rr=certify(w,delta,T,[.249],A,C,bound=0,heldout_bound=0,max_norm=.3,step=1,expected_step=1,expected_sha=digest(w))
  assert rr["changed_coordinates"]==1 and c[j]==.25;manual_ok+=1
  got=screen_coordinates(w,T,[.249],A,C,bound=0,heldout_bound=0,max_norm=.3,step=1,expected_step=1,expected_sha=digest(w))
  assert len(got)==1 and got[0][0]==j;screen_ok+=1
a=np.eye(4)
try:proposal(a,a[[0]],[.1],1)
except Rejected:fails+=1
else:raise AssertionError("infeasible target accepted")
# Independent exact two-dimensional determinant geometry.
r=random.Random(2027);exact=0
for _ in range(4000):
    ax,ay,hx,hy=[r.randrange(1,65536) for __ in range(4)]
    D=ax*hy-ay*hx
    if D==0:continue
    tau=r.randrange(1,100)
    dx=Fraction(-ay*tau,D);dy=Fraction(ax*tau,D)
    assert ax*dx+ay*dy==0 and hx*dx+hy*dy==tau
    exact+=1
print(json.dumps({"fresh_checkpoint_cases":cases,"identical_proposal_hashes":hash_matches,"manual_single_weight_cases":manual_ok,"automatic_coordinate_localization_cases":screen_ok,"rejected_bad_cases":fails,"exact_rational_geometry_cases":exact,"max_protected_logit_drift":max_protected,"max_target_gain_error":max_target_error,"scope":"synthetic frozen features, not real Paris neuron or live model quality"}))
