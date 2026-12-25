"""Exact integer/Fraction IEEE binary32 round-to-nearest ties-even oracle.
No libm, no float64 intermediate or platform FMA. Actual GPU/CPU bit capture separately.
"""
from fractions import Fraction as Q
import random,struct,json,argparse,pathlib
def p2(e):return Q(2**e) if e>=0 else Q(1,2**(-e))
def decode(x):
 sign=-1 if x>>31 else 1;e=(x>>23)&255;m=x&0x7fffff
 assert e<255
 return sign*(Q(m)*p2(-149) if e==0 else Q((1<<23)|m)*p2(e-150))
def near(x):
 assert x>=0;n,d=x.numerator,x.denominator;q,r=divmod(n,d)
 return q+int(2*r>d or (2*r==d and q%2))
def encode(x,zero_sign=0):
 if x==0:return zero_sign<<31
 sign=int(x<0);x=abs(x)
 if x<p2(-126):
  m=near(x/p2(-149));assert m<=1<<23
  return (sign<<31)|m
 e=x.numerator.bit_length()-x.denominator.bit_length()
 if x<p2(e):e-=1
 m=near(x/p2(e-23))
 if m==1<<24:e+=1;m>>=1
 assert -126<=e<=127 and (1<<23)<=m<(1<<24)
 return (sign<<31)|((e+127)<<23)|(m-(1<<23))
def mul(a,b):return encode(decode(a)*decode(b),((a^b)>>31)&1)
def div(a,b):assert decode(b)!=0;return encode(decode(a)/decode(b),((a^b)>>31)&1)
def add(a,b):
 x=decode(a)+decode(b);return encode(x,1 if a==0x80000000 and b==0x80000000 else 0)
def sub(a,b):return add(a,b^0x80000000)
ONE=0x3f800000
def blend(a,b,wa,wb):return add(mul(wa,a),mul(wb,b))
def euler(z,d,s,n):u=div(n,s);v=sub(ONE,u);return blend(z,d,u,v)
def bit(x):return int.from_bytes(struct.pack('>f',x),'big')
def check(c):
 op=c['op'];args=c['args']
 if op=='euler':
  z,d,s,n=args;ratio=decode(n)/decode(s);ideal=ratio*decode(z)+(1-ratio)*decode(d);actual=euler(*args);bound=Q(56,1<<24)
 elif op=='blend':
  a,b,wa,wb=args;ideal=decode(a)*decode(wa)+decode(b)*decode(wb);actual=blend(*args);bound=Q(32,1<<24)
 elif op=='vjp':
  g,w=args;ideal=decode(g)*decode(w);actual=mul(*args);bound=Q(8,1<<24)
 else:raise ValueError(op)
 error=abs(decode(actual)-ideal);assert error<=bound
 return actual,error
def make():
 r=random.Random(252025);cases=[]
 # float32 inputs restricted to bounded physically admissible finite domain.
 edges=[0,0x80000000,1,0x80000001,0x007fffff,0x00800000,bit(-8.),bit(8.),bit(-1.),bit(1.)]
 co=[0,1,bit(.5),bit(1.),0x3f7fffff,0x00800000]
 for i in range(2048):
  a=r.choice(edges) if i%3==0 else bit(r.uniform(-8,8));b=r.choice(edges) if i%5==0 else bit(r.uniform(-8,8))
  wa=r.choice(co) if i%3==0 else bit(r.random());wb=r.choice(co) if i%5==0 else bit(r.random())
  s=bit(2**r.uniform(-20,mathlog2_80));n=r.choice([0,s,mul(s,wa)]) if i%2 else bit(float(decode(s))*r.random())
  if decode(n)>decode(s):n=s
  cases += [{'op':'blend','args':[a,b,wa,wb]},{'op':'euler','args':[a,b,s,n]},{'op':'vjp','args':[a,wa]}]
 for a in edges:
  for b in edges:
   cases.append({'op':'blend','args':[a,b,ONE,ONE]})
 return cases
mathlog2_80=6.321928094887363
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--actual');a=ap.parse_args()
 cases=make();worst={}
 for c in cases:
  actual,e=check(c);c['expected_bits']=actual;worst[c['op']]=max(e,worst.get(c['op'],Q(0)))
 if a.actual:
  recv=json.loads(pathlib.Path(a.actual).read_text());assert len(recv)==len(cases)
  assert all(x==c['expected_bits'] for x,c in zip(recv,cases))
 pathlib.Path(a.out).write_text(json.dumps({'cases':cases,'exact_rational_bound_max':{k:str(v) for k,v in worst.items()},'native_bit_match':a.actual is not None},indent=2)+'\n')
if __name__=='__main__':main()
