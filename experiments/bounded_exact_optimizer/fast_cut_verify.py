"""Independent exact balanced QUBO certificate check, vectorized bounded enumeration.
No solver calls and no reliance on native subset state; integer bit matrix and exact scores.
"""
import numpy as np
from math import comb
import verify as V
def verify_cut(m,r,edges,ones,fix=True,block=8192):
 n=len(m['c']);V.need(2<=n<=22 and 0<=ones<=n-int(fix) and 1<=block<=32768,"bounded cut verifier")
 V.need(V.pr(m,r['x'])==r['objective'],"witness")
 expected=comb(n-int(fix),ones);a=np.array([i for i,j,w in edges],dtype=np.int64);b=np.array([j for i,j,w in edges],dtype=np.int64);w=np.array([w for i,j,w in edges],dtype=np.int64)
 # Separate bit-sliced vector traversal; full candidate hypercube, exact balance mask,
 # exact integer XOR scores, independent of native loop or candidate assignment.
 if len(w):V.need(w.min()>=0 and w.max()<=1000000,"bounded weights")
 V.need(len(w)<=231,"edge count")
 cols=np.arange(n,dtype=np.uint32);high=-1;cnt=0
 for lo in range(0,1<<(n-int(fix)),block):
  hi=min(lo+block,1<<(n-int(fix)))
  masks=np.arange(lo,hi,dtype=np.uint32)<<np.uint32(int(fix))
  X=((masks[:,None]>>cols)&1).astype(np.uint8)
  X=X[X.sum(axis=1)==ones]
  cnt+=len(X)
  if not len(X):continue
  z=(X[:,a]^X[:,b]).astype(np.int64)@w
  high=max(high,int(z.max()))
 V.need(cnt==expected==r['certificate']['balanced_enumeration'] and high==r['objective'],"exact balance and optimum")
 return True
