"""Exact rational complex-root box isolation and independent certificate checker.

No dependency beyond Python stdlib. All finite-degree nonzero polynomials over Q(i)
are supported in principle, subject to explicit resource limits. Never emit a
successful certificate when resource limits prevent completion.
"""
from fractions import Fraction as Q
from collections import deque
from dataclasses import dataclass
import json, math, sys

class Unsupported(ValueError): pass
class BudgetExceeded(Unsupported): pass
class BoundaryUncertified(Unsupported): pass

def rational(x):
    if isinstance(x,bool) or not isinstance(x,(int,str,Q)):raise Unsupported("coefficients must be exact rational numbers")
    try:return Q(x)
    except (ValueError,ZeroDivisionError) as e:raise Unsupported("invalid rational") from e

@dataclass(frozen=True)
class Gaussian:
    re:Q
    im:Q
    def __bool__(self):return bool(self.re or self.im)
    def __eq__(self,other):
        try:q=gaussian(other)
        except (TypeError,ValueError):return False
        return self.re==q.re and self.im==q.im
    def __add__(self,other):
        q=gaussian(other);return Gaussian(self.re+q.re,self.im+q.im)
    __radd__=__add__
    def __neg__(self):return Gaussian(-self.re,-self.im)
    def __sub__(self,other):return self+-gaussian(other)
    def __rsub__(self,other):return gaussian(other)+-self
    def __mul__(self,other):
        q=gaussian(other);return Gaussian(self.re*q.re-self.im*q.im,self.re*q.im+self.im*q.re)
    __rmul__=__mul__
    def __truediv__(self,other):
        q=gaussian(other);den=q.re*q.re+q.im*q.im
        if not den:raise ZeroDivisionError("zero Gaussian rational")
        z=self*Gaussian(q.re,-q.im);return Gaussian(z.re/den,z.im/den)
    def __rtruediv__(self,other):return gaussian(other)/self

def gaussian(a):
    if isinstance(a,Gaussian):return a
    if isinstance(a,(list,tuple)) and len(a)==2:return Gaussian(rational(a[0]),rational(a[1]))
    if isinstance(a,dict) and set(a)=={"re","im"}:return Gaussian(rational(a["re"]),rational(a["im"]))
    return Gaussian(rational(a),Q(0))
def coefficient(a):
    if isinstance(a,(Gaussian,list,tuple,dict)):
        q=gaussian(a)
        return q if q.im else q.re
    return rational(a)
def as_pair(a):
    return (a.re,a.im) if isinstance(a,Gaussian) else (a,Q(0))
def coefficient_bound(a):
    # L1 norm is an exact, conservative upper bound on complex modulus.
    r,i=as_pair(a);return abs(r)+abs(i)

def trim(p):
    p=list(p)
    while p and not p[-1]:p.pop()
    return tuple(p)
def poly(p):return trim(tuple(coefficient(x) for x in p))
def monic(p):
    if not p:raise Unsupported("zero polynomial has infinitely many roots")
    return tuple(x/p[-1] for x in p)
def mul(a,b):
    if not a or not b:return ()
    c=[Q(0)]*(len(a)+len(b)-1)
    for i,x in enumerate(a):
        for j,y in enumerate(b):c[i+j]+=x*y
    return trim(c)
def power(p,n):
    r=(Q(1),)
    while n:
        if n&1:r=mul(r,p)
        n//=2
        if n:p=mul(p,p)
    return r
def deriv(p):return trim([i*p[i] for i in range(1,len(p))])
def divrem(a,b):
    if not b:raise Unsupported("zero polynomial divisor")
    x=list(a);q=[Q(0)]*max(0,len(a)-len(b)+1)
    while len(x)>=len(b):
        j=len(x)-len(b);t=x[-1]/b[-1];q[j]=t
        for i,y in enumerate(b):x[i+j]-=t*y
        x=list(trim(x))
    return trim(q),trim(x)
def divexact(a,b):
    q,r=divrem(a,b)
    if r:raise ArithmeticError("nonexact division")
    return q
def gcd(a,b):
    while b:a,b=b,divrem(a,b)[1]
    return monic(a) if a else ()
def squarefree_factors(p):
    p=monic(p)
    if len(p)==1:return []
    c=gcd(p,deriv(p));w=divexact(p,c);i=1;f=[]
    while len(w)>1:
        y=gcd(w,c);z=divexact(w,y)
        if len(z)>1:f.append((monic(z),i))
        w=y;c=divexact(c,y);i+=1
    return f

def bnd(p):
    # Strict leading-term dominance on |z|>=B, hence every root is inside.
    p=monic(p);n=len(p)-1;B=1
    while sum(coefficient_bound(p[i])*B**i for i in range(n))>=B**n:B*=2
    return B

def iadd(a,b):return a[0]+b[0],a[1]+b[1]
def isub(a,b):return a[0]-b[1],a[1]-b[0]
def imul(a,b):
    t=[x*y for x in a for y in b]
    return min(t),max(t)
def cmul(a,b):return a[0]*b[0]-a[1]*b[1],a[0]*b[1]+a[1]*b[0]
def evalc(p,z):
    v=(Q(0),Q(0))
    for a in reversed(p):
        x,y=cmul(v,z);cr,ci=as_pair(a);v=x+cr,y+ci
    return v
def interval_horner(coefficients,zr,zi):
    vr=(Q(0),Q(0));vi=(Q(0),Q(0))
    for cr,ci in reversed(coefficients):
        wr=iadd(isub(imul(vr,zr),imul(vi,zi)),(cr,cr))
        wi=iadd(iadd(imul(vr,zi),imul(vi,zr)),(ci,ci))
        vr,vi=wr,wi
    return vr,vi

def shift_coefficients(p,center):
    # Exact synthetic Taylor expansion P(center+u) over Q(i).
    co=[]
    for a in reversed(p):
        new=[(Q(0),Q(0)) for _ in range(len(co)+1)]
        for i,c in enumerate(co):
            x,y=cmul(center,c);new[i]=(new[i][0]+x,new[i][1]+y)
            new[i+1]=(new[i+1][0]+c[0],new[i+1][1]+c[1])
        ar,ai=as_pair(a);new[0]=(new[0][0]+ar,new[0][1]+ai);co=new
    return co

def enclosure(p,a,b):
    # Exact interval Horner; if dependency obscures exclusion, independently
    # evaluate the exact shifted polynomial on the centered segment.
    zr=(min(a[0],b[0]),max(a[0],b[0]));zi=(min(a[1],b[1]),max(a[1],b[1]))
    direct=interval_horner([as_pair(c) for c in p],zr,zi)
    if excludes_zero(direct):return direct
    m=((a[0]+b[0])/2,(a[1]+b[1])/2)
    dr=(zr[0]-m[0],zr[1]-m[0]);di=(zi[0]-m[1],zi[1]-m[1])
    shifted=interval_horner(shift_coefficients(p,m),dr,di)
    result=tuple((max(x[0],y[0]),min(x[1],y[1])) for x,y in zip(direct,shifted))
    if any(lo>hi for lo,hi in result):raise ArithmeticError("inconsistent interval bounds")
    return result
def excludes_zero(box):
    return any(a>0 or b<0 for a,b in box)
def crossing(a,b):
    # Half-open ray rule, exact rational determinant; polygon avoids zero.
    det=a[0]*b[1]-a[1]*b[0]
    if a[1]<=0<b[1] and det>0:return 1
    if b[1]<=0<a[1] and det<0:return -1
    return 0
def corners(box):
    x0,x1,y0,y1=box
    return ((x0,y0),(x1,y0),(x1,y1),(x0,y1),(x0,y0))
def point(a,b,t):return a[0]+t*(b[0]-a[0]),a[1]+t*(b[1]-a[1])
def overlap(a,b):
    # Touching boundaries are fine: every accepted boundary is root-free.
    return max(a[0],b[0])<min(a[1],b[1]) and max(a[2],b[2])<min(a[3],b[3])
@dataclass
class Budget:
    max_work:int=3000000
    work:int=0
    def tick(self):
        self.work+=1
        if self.work>self.max_work:raise BudgetExceeded("exact interval work limit exceeded")

def contour(p,box,budget,max_depth):
    """Return exact boundary partition and winding count, or fail explicitly."""
    cs=corners(box);partitions=[];winding=0
    for a,b in zip(cs,cs[1:]):
        todo=[(Q(0),Q(1),0)];edges=[Q(0)]
        while todo:
            lo,hi,depth=todo.pop();budget.tick()
            x,y=point(a,b,lo),point(a,b,hi)
            if excludes_zero(enclosure(p,x,y)):
                winding+=crossing(evalc(p,x),evalc(p,y));edges.append(hi)
            else:
                if depth>=max_depth:raise BoundaryUncertified("possible boundary root or depth limit")
                m=(lo+hi)/2;todo.append((m,hi,depth+1));todo.append((lo,m,depth+1))
        partitions.append(edges)
    if not 0<=winding<=len(p)-1:raise ArithmeticError("impossible winding count")
    return {"box":list(box),"edges":partitions,"count":winding}

def splits(n):
    # Finite, distinct rational candidate fractions in [1/4,3/4].
    # More than degree n choices guarantee at least one root-free split line.
    n=max(2,n+1);d=4*n
    order=sorted(range(n,3*n+1),key=lambda j:(abs(j-2*n),j))
    return [Q(j,d) for j in order]

def split_box(box,t,axis):
    x0,x1,y0,y1=box
    if axis==0:
        m=x0+t*(x1-x0);return (x0,m,y0,y1),(m,x1,y0,y1)
    m=y0+t*(y1-y0);return (x0,x1,y0,m),(x0,x1,m,y1)
def isolate(coefficients,bits=12,max_work=3000000,max_depth=None):
    p=poly(coefficients)
    if not p:raise Unsupported("zero polynomial has infinitely many roots")
    if type(bits)!=int or bits<0 or bits>4096:raise Unsupported("bits must be an integer in [0,4096]")
    if type(max_work)!=int or max_work<=0:raise Unsupported("invalid work budget")
    factors=squarefree_factors(p)
    if not factors:return {"schema":1,"bits":bits,"bound":1,"factors":[],"roots":[],"work":0}
    sf=(Q(1),)
    for f,m in factors:sf=mul(sf,f)
    n=len(sf)-1;B=bnd(sf);bound=Q(B)
    if max_depth is None:max_depth=max(24,bits+2*n+8)
    budget=Budget(max_work);target=Q(1,1<<bits)
    start=(-bound,bound,-bound,bound);whole=contour(sf,start,budget,max_depth)
    if whole["count"]!=n:raise ArithmeticError("initial root conservation")
    todo=deque([whole]);roots=[]
    while todo:
        item=todo.popleft();box=tuple(item["box"]);count=item["count"]
        if not count:continue
        w=box[1]-box[0];h=box[3]-box[2]
        if count==1 and max(w,h)<=target:
            chosen=None
            for i,(f,m) in enumerate(factors):
                # Reuse the enclosing contour when the factor is the full squarefree polynomial.
                fc=item if f==sf else contour(f,box,budget,max_depth)
                if fc["count"]==1:
                    if chosen is not None:raise ArithmeticError("overlapping squarefree factors")
                    chosen=(i,m,fc["edges"])
                elif fc["count"]!=0:raise ArithmeticError("factor count inconsistent")
            if chosen is None:raise ArithmeticError("root missing from decomposition")
            i,m,edges=chosen;roots.append({"box":list(box),"edges":item["edges"],"factor":i,"factor_edges":edges,"multiplicity":m})
            continue
        axis=0 if w>=h else 1;children=None
        for t in splits(n):
            try:
                a,b=split_box(box,t,axis)
                c1=contour(sf,a,budget,max_depth);c2=contour(sf,b,budget,max_depth)
                if c1["count"]+c2["count"]!=count:raise ArithmeticError("split root conservation")
                children=(c1,c2);break
            except BoundaryUncertified:continue
        if children is None:raise BoundaryUncertified("could not certify a root-free split")
        todo.extend(x for x in children if x["count"])
    roots.sort(key=lambda r:tuple(r["box"]))
    cert={"schema":1,"bits":bits,"bound":B,"factors":[{"poly":list(f),"multiplicity":m} for f,m in factors],"roots":roots,"work":budget.work}
    if not verify(p,cert):raise ArithmeticError("independent certificate checker refused generated result")
    return cert

def verify_contour(p,box,edges,max_segments=3000000,ray_table=None):
    """Checker validates supplied subdivisions, not generator search or counts."""
    if not isinstance(edges,list) or len(edges)!=4:return None
    count=0;total=0;cs=corners(box)
    for a,b,ts in zip(cs,cs[1:],edges):
        if not isinstance(ts,list) or len(ts)<2 or ts[0]!=0 or ts[-1]!=1:return None
        if not all(isinstance(t,Q) for t in ts):return None
        total+=len(ts)-1
        if total>max_segments:return None
        for t,u in zip(ts,ts[1:]):
            if not 0<=t<u<=1:return None
            x,y=point(a,b,t),point(a,b,u)
            if not excludes_zero(enclosure(p,x,y)):return None
            za,zb=evalc(p,x),evalc(p,y)
            if ray_table is None:count+=crossing(za,zb)
            else:
                sign=lambda q:0 if q==0 else 1 if q<0 else 2
                det=za[0]*zb[1]-za[1]*zb[0]
                code=ray_table[(sign(za[1]),sign(zb[1]),sign(det))]
                count+=1 if code==1 else -1 if code==2 else 0
    return count

def expected_ray_table():
    return {(a,b,d):(1 if a<=1 and b==2 and d==2 else 2 if b<=1 and a==2 and d==1 else 0) for a in range(3) for b in range(3) for d in range(3)}

def verify(coefficients,cert,ray_table=None):
    """Independent checker:
       product identity, monic square-free factors, pairwise coprime, strict root
       bound, certified contour winding, width/disjointness and degree conservation.
       It never calls isolate, contour, or squarefree_factors.
    """
    try:
        if ray_table is not None and ray_table!=expected_ray_table():return False
        p=poly(coefficients)
        if not p or not isinstance(cert,dict) or set(cert)!={"schema","bits","bound","factors","roots","work"}:return False
        if type(cert["schema"])!=int or cert["schema"]!=1 or type(cert["bits"])!=int or not 0<=cert["bits"]<=4096:return False
        if type(cert["bound"])!=int or cert["bound"]<1 or type(cert["work"])!=int or cert["work"]<0:return False
        n=len(p)-1;fs=cert["factors"];roots=cert["roots"]
        if not isinstance(fs,list) or not isinstance(roots,list):return False
        if n==0:return not fs and not roots and cert["bound"]==1
        if not fs or len(fs)>n or len(roots)>n:return False
        factors=[];product=(Q(1),);sf=(Q(1),);degree=0;mseen=set()
        for f in fs:
            if not isinstance(f,dict) or set(f)!={"poly","multiplicity"}:return False
            m=f["multiplicity"];a=f["poly"]
            if type(m)!=int or not 1<=m<=n or m in mseen:return False
            if not isinstance(a,list) or not all(isinstance(x,(Q,Gaussian)) for x in a) or len(a)<2 or a[-1]!=1:return False
            a=tuple(a);mseen.add(m)
            if gcd(a,deriv(a))!=(Q(1),):return False
            if any(gcd(a,b)!=(Q(1),) for b,_ in factors):return False
            degree+=(len(a)-1)*m
            if degree>n:return False
            product=mul(product,power(a,m));sf=mul(sf,a);factors.append((a,m))
        if degree!=n or product!=monic(p):return False
        B=cert["bound"];ns=len(sf)-1
        if B**ns<=sum(coefficient_bound(sf[i])*B**i for i in range(ns)):return False
        if len(roots)!=ns:return False
        width=Q(1,1<<cert["bits"]);seen=[];total=0;fac_counts=[0]*len(factors)
        for root in roots:
            if not isinstance(root,dict) or set(root)!={"box","edges","factor","factor_edges","multiplicity"}:return False
            box=root["box"];i=root["factor"]
            if not isinstance(box,list) or len(box)!=4 or not all(isinstance(x,Q) for x in box):return False
            if type(i)!=int or not 0<=i<len(factors) or type(root["multiplicity"])!=int:return False
            if root["multiplicity"]!=factors[i][1]:return False
            x0,x1,y0,y1=box
            if not (-B<=x0<x1<=B and -B<=y0<y1<=B and max(x1-x0,y1-y0)<=width):return False
            if any(overlap(box,b) for b in seen):return False
            if verify_contour(sf,box,root["edges"],ray_table=ray_table)!=1:return False
            if verify_contour(factors[i][0],box,root["factor_edges"],ray_table=ray_table)!=1:return False
            seen.append(box);fac_counts[i]+=1;total+=root["multiplicity"]
        return total==n and all(k==len(f[0])-1 for k,f in zip(fac_counts,factors))
    except (KeyError,IndexError,TypeError,ValueError,ZeroDivisionError,ArithmeticError,OverflowError):return False

def jsonable(v):
    if isinstance(v,Q):return str(v)
    if isinstance(v,Gaussian):return {'re':str(v.re),'im':str(v.im)}
    if isinstance(v,list):return [jsonable(a) for a in v]
    if isinstance(v,dict):return {k:jsonable(a) for k,a in v.items()}
    return v
def decode(v):
    if isinstance(v,str):return rational(v)
    if isinstance(v,list):return [decode(a) for a in v]
    if isinstance(v,dict):
        if set(v)=={'re','im'}:return gaussian(v)
        return {k:decode(a) for k,a in v.items()}
    return v
def main():
    if len(sys.argv)!=3 or sys.argv[1] not in ("solve","verify"):
        raise SystemExit("usage: python complex_roots.py solve input.json | verify certificate.json")
    with open(sys.argv[2]) as f:a=json.load(f)
    try:
        if sys.argv[1]=="solve":
            c=isolate(a["coefficients"],a.get("bits",12),a.get("max_work",3000000))
            print(json.dumps({"coefficients":a["coefficients"],"certificate":jsonable(c)}))
        else:
            ok=verify(a["coefficients"],decode(a["certificate"]));print(json.dumps({"verified":ok}))
            if not ok:raise SystemExit(1)
    except (Unsupported,ArithmeticError) as e:
        print(json.dumps({"status":"unsupported","reason":str(e)}));raise SystemExit(2)
if __name__=="__main__":main()

