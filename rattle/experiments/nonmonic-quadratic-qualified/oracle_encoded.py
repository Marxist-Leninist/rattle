from fractions import Fraction as F
import itertools,random,json
def trim(x):
 while x and not x[-1]:x.pop()
 return x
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
def calc(a,b,c,f,d,e):
 A=a*f;B=f*b;C=f*c;D=a*d;E=a*e
 if B==D:return 2 if C==E else 0
 q=B-D;v=E-C
 return int(A*v*v+B*v*q+C*q*q==0)
def encoded(a,b,c,f,d,e):
 A=a*f
 B=f*(b+8)+32-8*f;C=f*(c+8)+32-8*f;D=a*(d+8)+32-8*a;E=a*(e+8)+32-8*a
 if B==D:return 2 if C==E else 0
 if B<D:B,C,D,E=D,E,B,C
 Q=B-D
 lhs=A*E*E+A*C*C+B*E*Q+32*C*Q+C*Q*Q
 rhs=2*A*E*C+B*C*Q+32*E*Q+32*Q*Q
 return int(lhs==rhs)
rng=random.Random(1247);cases=list((a,b,c,f,d,e) for a,f in itertools.product(range(1,5),repeat=2) for b,c,d,e in itertools.product(range(-2,3),repeat=4))
cases.extend((rng.randint(1,4),rng.randint(-8,8),rng.randint(-8,8),rng.randint(1,4),rng.randint(-8,8),rng.randint(-8,8)) for _ in range(20000))
counts=[0,0,0];roots=0
for a,b,c,f,d,e in cases:
 p=[c,b,a];q=[e,d,f];g=gcd(p,q);got=calc(a,b,c,f,d,e);assert got==g==encoded(a,b,c,f,d,e);counts[g]+=1
 if g==1:
  x=F(a*e-f*c,f*b-a*d);assert a*x*x+b*x+c==f*x*x+d*x+e==0
  w=x+F(1,abs(f*b-a*d));assert a*w*w+b*w+c!=0 or f*w*w+d*w+e!=0;roots+=1
print(json.dumps({'cases':sum(counts),'degree_counts':counts,'root_certificates':roots,'altered_root_rejected':roots}))
