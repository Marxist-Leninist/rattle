"""Independent targeted exact unit/equal-denominator and raw division oracle."""
import sys,struct,subprocess,random
from fractions import Fraction as F
sys.path.insert(0,'../..')
from native_big_backend import wire
r=random.Random(125317)
p=subprocess.Popen(['./arith-oracle'],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
def call(op,a,b,cap=2048):
 v=struct.pack('<BH',op,cap)+wire(F(a))+wire(F(b))
 p.stdin.write(struct.pack('<I',len(v))+v);p.stdin.flush()
 n=struct.unpack('<I',p.stdout.read(4))[0];return p.stdout.read(n)
def rat(x,i):
 sign,n,d=struct.unpack_from('<BHH',x,i);i+=5
 w=struct.unpack_from('<'+'I'*(n+d),x,i);assert sign in (0,1)
 a=sum(z<<(32*j) for j,z in enumerate(w[:n]))*(-1 if sign else 1);b=sum(z<<(32*j) for j,z in enumerate(w[n:]))
 q=F(a,b);assert q.numerator==a and q.denominator==b
 return q,i+4*(n+d)
def divcheck(out,a,b):
 assert out[0]==0; q,i=rat(out,1);rem,k=rat(out,i);assert k==len(out)
 assert q.denominator==rem.denominator==1 and q*b+rem==a and 0<=rem<b
 assert (q,rem)==divmod(a,b)
 return q,rem
nraw=nr=mut=0
# Multi-limb equal, near-equal, sparse and dense quotient patterns, exact and nonexact remainder.
for bits in (32,63,64,65,96,128,256,512,1024):
 for k in range(80):
  b=(1<<(bits-1))|r.getrandbits(bits-1)
  q=r.choice([0,1,2,(1<<r.randrange(1,257)),(1<<r.randrange(1,257))-1,r.getrandbits(256)])
  rem=r.choice([0,b-1,r.randrange(b)])
  a=b*q+rem
  qq,rr=divcheck(call(5,a,b),a,b);nraw+=1
  # independent incorrect quotient/remainder controls (not compiled mutants)
  for u,v in [(qq+1,rr),(qq,rr+b),(qq,rr-1)]:
   assert not (u*b+v==a and 0<=v<b);mut+=1
for bits in (32,64,128,256,512):
 for _ in range(64):
  a=F(r.getrandbits(bits)|1,r.getrandbits(bits)|1)
  f=r.choice([F(1),F(-1),a,-a,1/a,-1/a,F(r.randrange(-100,101),a.denominator),F(a.numerator,r.getrandbits(bits)|1)])
  for op in range(5):
   if op==3 and not f:continue
   out=call(op,a,f);assert out[0]==0
   if op==4:assert struct.unpack('<b',out[1:])[0]==(a>f)-(a<f)
   else:
    q,i=rat(out,1);assert i==len(out);assert q==[lambda:a+f,lambda:a-f,lambda:a*f,lambda:a/f][op]()
   nr+=1
assert call(5,1,0)==b'\x02'
assert call(5,-1,2)==b'\x02'
assert call(3,1,0)==b'\x02'
assert call(2,1<<63,4,64)==b'\x01'
p.stdin.close();assert p.wait()==0
print(dict(raw_division_cases=nraw,targeted_rational_ops=nr,forged_quotient_remainder_rejected=mut,domain_cap_controls=4))
