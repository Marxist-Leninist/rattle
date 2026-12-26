from forced import build,get
from coefficient import coefficient
from fractions import Fraction as F
import random,math,json
def direct(c,a,d,b,n,m=None):
    a=list(a);b=list(b);k=len(c);l=len(d)
    norm=lambda x:x%m if m else x
    while len(a)<=n:
        t=len(a)-k
        while len(b)<=t:b.append(norm(sum(x*b[-i-1] for i,x in enumerate(d))))
        a.append(norm(sum(x*a[-i-1] for i,x in enumerate(c))+b[t]))
    return norm(a[n])
def mm(a,b,m):
    return [[sum(x*y for x,y in zip(r,c))%m for c in zip(*b)] for r in a]
def huge(c,a,d,b,n,m):
    k=len(c);l=len(d);N=k+l
    if n<k:return a[n]%m
    A=[[0]*N for _ in range(N)]
    A[0][:k]=c;A[0][k]=1
    for j in range(1,k):A[j][j-1]=1
    for j in range(l-1):A[k+j][k+j+1]=1
    A[-1][k:]=d[::-1]
    B=[[int(i==j) for j in range(N)] for i in range(N)];p=n-k+1
    while p:
        if p&1:B=mm(B,A,m)
        A=mm(A,A,m);p//=2
    return sum(x*y for x,y in zip(B[0],a[::-1]+b))%m
r=random.Random(63614);exact=modular=far=wrong=0
for i in range(180):
    k=r.randint(1,5);l=r.randint(1,5)
    v=lambda:F(r.randint(-3,3),r.randint(1,5))
    c=[v() for _ in range(k)];a=[v() for _ in range(k)];d=[v() for _ in range(l)];b=[v() for _ in range(l)]
    p,q=build(c,a,d,b)
    for n in (0,k-1,k,k+1,r.randrange(k,60)):
        want=direct(c,a,d,b,n);assert coefficient(p,q,n)==want;exact+=1
        if n>=k:wrong+=get(c,a,d,[0]*l,n)!=want
for i in range(140):
    m=r.choice([4,9,16,25,100,65536,1000000007]);k=r.randint(1,5);l=r.randint(1,5)
    den=[j for j in range(1,10) if math.gcd(j,m)==1]
    v=lambda:F(r.randint(-4,4),r.choice(den))
    c=[v() for _ in range(k)];a=[v() for _ in range(k)];d=[v() for _ in range(l)];b=[v() for _ in range(l)]
    lift=lambda z:[(x.numerator*pow(x.denominator,-1,m))%m for x in z]
    u,s,w,t=map(lift,(c,a,d,b))
    for n in (k-1,k,r.randrange(k,80)):
        assert get(c,a,d,b,n,m)==direct(u,s,w,t,n,m);modular+=1
    if i<80:
        n=r.randrange(10**9,10**12)
        assert get(c,a,d,b,n,m)==huge(u,s,w,t,n,m);far+=1
for args in [([1],[0],[],[],None),([1],[0],[1],[F(1,2)],4),([1],[0],[True],[0],None),([1],[0],[1],[0],1),([1],[0],[1],[],None)]:
    try:build(*args)
    except ValueError:pass
    else:raise AssertionError(args)
# a_n=2a_(n-1)+2^(n-1), a_0=0: n*2^(n-1).
assert all(get([2],[0],[2],[1],n)==(n*2**(n-1) if n else 0) for n in range(15))
print(json.dumps(dict(exact=exact,modular=modular,huge_modular=far,omitted_forcing_detected=wrong,invalid_rejected=5,resonant_exponential=True,native_rattle=False),sort_keys=True))
