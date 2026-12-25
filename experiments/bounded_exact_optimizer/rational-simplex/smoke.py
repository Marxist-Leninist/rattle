import simplex as S,check as C
from fractions import Fraction as F
for m,expected in [
 (S.model([1,2],[[1,1]],[1],[[0,3],[0,3]]),F(2)),
 (S.model([2,1],[[-1,-1]],[ -1],[[0,3],[0,2]]),F(8)),
 (S.model([1],[[-1],[1]],[-2,1],[[0,3]]),None),
 (S.model([1,1],[[1,1],[-1,-1]],[1,-1],[[-1,2],[-1,2]]),F(1)),
 (S.model([1],[[2]],[1],[[0,2]]),F(1,2))]:
 r=S.lp(m);assert C.lp(m,r);assert r.get('objective')==expected
m=S.model([3,2],[[2,3]],[5],[[0,2],[0,3]],[True,False])
for lim in [0,1,20]:
 r=S.milp(m,lim);assert C.milp(m,r)
if lim==20:assert r['lower']==F(20,3)
print('5 exact LP and 3 cutoff MIP smoke proofs')
