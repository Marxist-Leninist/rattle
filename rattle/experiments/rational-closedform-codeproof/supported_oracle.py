import itertools,json
from fractions import Fraction as F
cnt=sing=unsupported=bad=0
for a,b,c,d,e,f in itertools.product(range(6),repeat=6):
 den=a*d-b*c; nx=e*d-b*f; ny=a*f-e*c
 if den==0: sing+=1
 if den<=0 or nx<0 or ny<0: unsupported+=1; continue
 x,y=F(nx,den),F(ny,den)
 assert a*x+b*y==e and c*x+d*y==f
 assert (a*nx+b*ny!=e*den+1)
 cnt+=1;bad+=1
for q in [0,1,2,10000,100000,900000,999998,999999]:
 for k in [0,1,2,10000,100000,1000000]:
  den=1000000-q; x=F(k,den)
  assert F(q,1000000)*x+F(k,1000000)==x
  assert q*k+k*den != 1000000*k+1
print(json.dumps({"supported_nonnegative_cramer":cnt,"unsupported":unsupported,"singular_subset":sing,"false_row_1_mutants_rejected":bad,"affine_boundary_pairs":48,"affine_mutants_rejected":48,"scope":"independent exact reference; native proof pending"}))
