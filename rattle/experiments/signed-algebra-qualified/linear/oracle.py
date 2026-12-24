import itertools,random,json
from fractions import Fraction as F
def solve(a,b,c,d,e,f):
 det=a*d-b*c
 if det:return 1,(F(e*d-b*f,det),F(a*f-e*c,det))
 if not any((a,b,c,d)):return (2,None) if e or f else (4,((0,0),(1,0),(0,1)))
 if a*f-e*c or b*f-e*d:return 2,None
 A,B,E=(a,b,e) if a or b else (c,d,f)
 return 3,((F(E,A),0),(F(-B,A),1)) if A else ((0,F(E,B)),(1,0))
def gauss(rows):
 rows=[list(map(F,r)) for r in rows]; pivot=0
 for col in range(2):
  k=next((k for k in range(pivot,2) if rows[k][col]),None)
  if k is None:continue
  rows[pivot],rows[k]=rows[k],rows[pivot]
  rows[pivot]=[v/rows[pivot][col] for v in rows[pivot]]
  for k in range(2):
   if k!=pivot:rows[k]=[v-rows[k][col]*w for v,w in zip(rows[k],rows[pivot])]
  pivot+=1
 if any(not r[0] and not r[1] and r[2] for r in rows):return 2
 return {0:4,1:3,2:1}[pivot]
r=random.Random(241226);counts=[0]*5;mutants=0;rankzero_mutants=0;checked=0
cases=itertools.chain(itertools.product(range(-2,3),repeat=6),(tuple(r.randrange(-8,9) for _ in range(6)) for _ in range(4096)))
for a,b,c,d,e,f in cases:
 k,z=solve(a,b,c,d,e,f);assert k==gauss([(a,b,e),(c,d,f)])
 A,B,C,D,E,G=[v+8 for v in (a,b,c,d,e,f)]
 def det0(a,b,c,d):return a*d+8*(b+c)==b*c+8*(a+d)
 assert det0(A,B,C,D)==(a*d==b*c)
 assert (A*D+8*(B+C)>B*C+8*(A+D))==(a*d>b*c)
 mutants+=det0(A,B,C,D)!=(A*D+8*(B+C)==B*C+8*(A+D)+1)
 cls=1 if not det0(A,B,C,D) else (4 if E==G==8 else 2) if A==B==C==D==8 else 2 if not det0(A,E,C,G) or not det0(B,E,D,G) else 3
 assert cls==k;rankzero_mutants+=A==B==C==D==E==8 and G!=8
 if k==1:
  x,y=z;assert (a*x+b*y,c*x+d*y)==(e,f);assert (a*(x+1)+b*y,c*(x+1)+d*y)!=(e,f)
 elif k==3:
  (x,y),(u,v)=z;assert (a*x+b*y,c*x+d*y)==(e,f) and (a*u+b*v,c*u+d*v)==(0,0) and (u or v)
 counts[k]+=1;checked+=1
print(json.dumps(dict(cases=checked,unique=counts[1],inconsistent=counts[2],rank_one_free=counts[3],rank_zero_free=counts[4],changed_det_disagreements=mutants,rankzero_mutant_witnesses=rankzero_mutants,scope='exact rational Python reference and bounded offset certificate; no native theorem yet')))
