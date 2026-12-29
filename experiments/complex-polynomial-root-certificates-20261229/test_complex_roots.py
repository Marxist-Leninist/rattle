import os
from native_verify import load_native_table
import json,copy,time,random
from complex_roots import *
NATIVE=load_native_table(os.environ["NATIVE_WINDING_ELF"],os.environ["NATIVE_WINDING_SHA"]) if "NATIVE_WINDING_ELF" in os.environ else None

import sympy as sp
T=time.monotonic();rows=[];total_roots=0;total_mult=0;oracle_boxes=0;mutants=0
x=sp.Symbol('x')
def sq(q):return sp.Rational(q.numerator,q.denominator)
def contains(box,z):return box[0]<z[0]<box[1] and box[2]<z[1]<box[3]
def run(name,p,bits=8,expected=None,unit_circle=False,oracle=True):
    global total_roots,total_mult,oracle_boxes,mutants
    t=time.monotonic();cert=isolate(p,bits=bits,max_work=1200000)
    assert verify(p,cert)
    if NATIVE is not None:assert verify(p,cert,ray_table=NATIVE)
    assert verify(p,decode(json.loads(json.dumps(jsonable(cert)))))
    if expected is not None:
        assert len(cert['roots'])==len(expected)
        for z,m in expected:
            hit=[r for r in cert['roots'] if contains(r['box'],z)]
            assert len(hit)==1,(name,z)
            assert hit[0]['multiplicity']==m
    if unit_circle:
        for r in cert['roots']:
            a,b,c,d=r['box'];m=lambda lo,hi:0 if lo<=0<=hi else min(lo**2,hi**2)
            assert m(a,b)+m(c,d)<=1<=max(a*a,b*b)+max(c*c,d*d)
    if oracle:
        # Exact, independently implemented SymPy rectangular root counts.
        P=sp.Poly(sum(sq(a)*x**i for i,a in enumerate(p)),x,domain=sp.QQ)
        S=P.sqf_part()
        for r in cert['roots']:
            a,b,c,d=r['box'];lo=sq(a)+sp.I*sq(c);hi=sq(b)+sp.I*sq(d)
            assert int(S.count_roots(lo,hi))==1,(name,r['box'])
            # SymPy count_roots may report multiplicity depending on method:
            # independently reconstruct the factor multiplicity via sqf_list.
            mm=sum(int(f.count_roots(lo,hi))*int(k) for f,k in P.sqf_list()[1])
            assert mm==r['multiplicity'];oracle_boxes+=1
    if cert['roots']:
        changes=[]
        c=copy.deepcopy(cert);c['roots'].pop();changes.append(c)
        c=copy.deepcopy(cert);c['roots'][0]['multiplicity']+=1;changes.append(c)
        c=copy.deepcopy(cert);c['roots'][0]['edges'][0][0]=Q(1,9);changes.append(c)
        c=copy.deepcopy(cert);c['roots'][0]['factor_edges'][0][-1]=Q(7,8);changes.append(c)
        c=copy.deepcopy(cert);c['roots'][0]['box'][1]=c['roots'][0]['box'][0];changes.append(c)
        c=copy.deepcopy(cert);c['factors'][0]['multiplicity']+=1;changes.append(c)
        if len(cert['roots'])>1:
            c=copy.deepcopy(cert);c['roots'][1]=copy.deepcopy(c['roots'][0]);changes.append(c)
        assert all(not verify(p,z) for z in changes);mutants+=len(changes)
    row={"case":name,"degree":len(p)-1,"bits":bits,"distinct_roots":len(cert['roots']),"multiplicity_sum":sum(r['multiplicity'] for r in cert['roots']),"interval_work":cert['work'],"seconds":round(time.monotonic()-t,3)}
    rows.append(row);total_roots+=row['distinct_roots'];total_mult+=row['multiplicity_sum'];print(json.dumps(row),flush=True)
    return cert
def make(linear,conj):
    p=(Q(1),);known=[]
    for a,m in linear:
        a=Q(a);p=mul(p,power((-a,Q(1)),m));known.append(((a,Q(0)),m))
    for a,b,m in conj:
        a,b=Q(a),Q(b);p=mul(p,power((a*a+b*b,-2*a,Q(1)),m));known.extend([((a,b),m),((a,-b),m)])
    return p,known
run('constant',(Q(7),),oracle=False)
for i in range(1,8):
    p,k=make([(Q(-i,3),1+i%3),(Q(i,5),1)],[(Q(i-2,7),Q(i+1,4),1+i%2)])
    run('constructed-'+str(i),p,6,k)
p,k=make([(Q(1),1),(Q(1)+Q(1,1<<48),2)],[])
run('cluster-48-bit',p,50,k)
p,k=make([(Q(1<<40),1),(-Q(1<<40),1)],[(Q(1,3),Q(1,5),2)])
run('wide-dynamic-range',p,4,k)
for n in (4,7,12,16):
    p=(Q(-1),)+(Q(0),)*(n-1)+(Q(1),)
    run('roots-of-unity-'+str(n),p,5,unit_circle=True,oracle=n<=12)
for i,p in enumerate(([-2,0,1],[2,0,1],[1,0,0,0,1],[3,2,-7,0,1],[-2,3,1,-5,0,1])):
    run('irrational-mixed-'+str(i),poly(p),8)
for f in (lambda:isolate([0,0]),lambda:isolate([1.5,1]),lambda:isolate([1,0,1],max_work=1),lambda:isolate([1,1],bits=-1)):
    try:f();raise AssertionError('expected rejection')
    except Unsupported:pass
out={'cases':len(rows),'distinct_roots':total_roots,'multiplicity_sum':total_mult,'independent_sympy_rectangles':oracle_boxes,'corrupt_certificates_rejected':mutants,'explicit_unsupported_controls':4,'rows':rows,'elapsed_seconds':round(time.monotonic()-T,3)}
out['native_table_lookups']=NATIVE.lookups if NATIVE is not None else 0
open('test-receipt.json','w').write(json.dumps(out,indent=2)+'\n');print('RESULT '+json.dumps({k:v for k,v in out.items() if k!='rows'}),flush=True)

