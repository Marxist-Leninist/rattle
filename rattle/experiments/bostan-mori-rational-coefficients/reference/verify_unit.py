import json,random,math
from coefficient import coefficient,run,F
baseline=run()
# Independent rational-to-residue conversion by extended gcd, then direct coefficient recurrence.
def egcd(a,b):
 if not b:return a,1,0
 g,x,y=egcd(b,a%b);return g,y,x-(a//b)*y
def residue(x,m):
 x=F(x);g,u,_=egcd(x.denominator,m);assert g==1;return (x.numerator*u)%m
def direct(p,q,n,m):
 p=[residue(x,m) for x in p];q=[residue(x,m) for x in q]
 g,u,_=egcd(q[0],m);assert g==1
 a=[]
 for i in range(n+1):a.append(((p[i] if i<len(p) else 0)-sum(q[j]*a[i-j] for j in range(1,min(i,len(q)-1)+1)))*u%m)
 return a[-1]
rng=random.Random(26512);nchecks=0
for _ in range(500):
 m=rng.choice([7,11,16,27,65536,1000000007]);k=rng.randrange(1,8)
 ds=[i for i in range(1,15) if math.gcd(i,m)==1]
 val=lambda:F(rng.randrange(-9,10),rng.choice(ds))
 p=[val() for _ in range(k)];q=[F(1,rng.choice(ds))]+[val() for _ in range(k)]
 n=rng.randrange(0,80)
 assert coefficient(p,q,n,m)==direct(p,q,n,m);nchecks+=1
bad=[([F(1,2)],[1],0,4),([1],[F(1,3)],3,9),([1],[2],0,4),([1],[1],1,0),([1],[1],1,1),([True],[1],0,None),([.1],[1],0,None),(['1/2'],[1],0,7)]
for v in bad:
 try:coefficient(*v);raise AssertionError(v)
 except ValueError:pass
# Regression witness for the known lossy integer conversion (historical old=0).
assert int(F(1,2)) % 7 == 0
witness_new=coefficient([F(1,2)],[1],0,7)
assert witness_new==4
print(json.dumps(dict(modular_rational_queries=nchecks,invalid_domains_rejected=len(bad),old_conversion_witness=0,correct_witness=witness_new,original_regression=baseline),sort_keys=True))
