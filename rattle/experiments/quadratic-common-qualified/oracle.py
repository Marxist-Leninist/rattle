from fractions import Fraction as F
import itertools,json
def trim(a):
 while a and not a[-1]:a.pop()
 return a
def gcd(a,b):
 a,b=list(map(F,a)),list(map(F,b))
 while b:
  r=a.copy()
  while r and len(r)>=len(b):
   q=r[-1]/b[-1];k=len(r)-len(b)
   for i,x in enumerate(b):r[i+k]-=q*x
   trim(r)
  a,b=b,r
 return len(a)-1
def common(b,c,e,q):
 return int(e*e+c*c+b*e*q+8*c*q+c*q*q==2*e*c+b*c*q+8*e*q+8*q*q)
def degree(b,c,d,e):
 if b==d:return 2 if c==e else 0
 if b>d:return common(b,c,e,b-d)
 return common(d,e,c,d-b)
counts=[0,0,0];valid_roots=0;mutant_reject=0
for b,c,d,e in itertools.product(range(17),repeat=4):
 expected=gcd([c-8,b-8,1],[e-8,d-8,1])
 got=degree(b,c,d,e);assert got==expected,(b,c,d,e,got,expected);counts[got]+=1
 if got==1:
  x=F(e-c,b-d);assert x*x+(b-8)*x+c-8==0 and x*x+(d-8)*x+e-8==0;valid_roots+=1
  q=abs(b-d);assert q>0
  x_bad=x+F(1,q)
  assert x_bad*x_bad+(b-8)*x_bad+c-8!=0 or x_bad*x_bad+(d-8)*x_bad+e-8!=0
  mutant_reject+=1
print(json.dumps({'cases':sum(counts),'gcd_degree_counts':counts,'shared_root_certificates':valid_roots,'altered_roots_rejected':mutant_reject}))
