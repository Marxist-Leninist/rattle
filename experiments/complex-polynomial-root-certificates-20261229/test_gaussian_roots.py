import os
from native_verify import load_native_table
import json,time,copy
from complex_roots import *
NATIVE=load_native_table(os.environ["NATIVE_WINDING_ELF"],os.environ["NATIVE_WINDING_SHA"]) if "NATIVE_WINDING_ELF" in os.environ else None

C=gaussian;I=C([0,1]);one=C(1)
rows=[]
def contains(box,z):
    return box[0]<z.re<box[1] and box[2]<z.im<box[3]
def run(name,p,bits,known=None,unit=False):
    t=time.monotonic();cert=isolate(p,bits=bits,max_work=2000000)
    assert verify(p,cert)
    if NATIVE is not None:assert verify(p,cert,ray_table=NATIVE)
    assert verify(p,decode(json.loads(json.dumps(jsonable(cert)))))
    if known is not None:
        assert len(known)==len(cert["roots"])
        for z,m in known:
            r=[r for r in cert["roots"] if contains(r["box"],z)]
            assert len(r)==1 and r[0]["multiplicity"]==m,(name,z)
    if unit:
        for r in cert["roots"]:
            a,b,c,d=r["box"];mn=lambda x,y:0 if x<=0<=y else min(x*x,y*y)
            assert mn(a,b)+mn(c,d)<=1<=max(a*a,b*b)+max(c*c,d*d)
    bad=copy.deepcopy(cert);bad["roots"][0]["multiplicity"]+=1;assert not verify(p,bad)
    bad=copy.deepcopy(cert);bad["factors"][0]["poly"][0]+=I;assert not verify(p,bad)
    row={"case":name,"degree":len(p)-1,"bits":bits,"distinct_roots":len(cert["roots"]),"multiplicity_sum":sum(r["multiplicity"] for r in cert["roots"]),"work":cert["work"],"seconds":round(time.monotonic()-t,3)}
    rows.append(row);print(json.dumps(row),flush=True)
def make(roots,leading=one):
    p=(leading,)
    for z,m in roots:p=mul(p,power((-z,one),m))
    return p
for i in range(1,5):
    roots=[(C([Q(i,3),Q(1,7)]),i),(C([Q(-2,i+1),Q(3,5)]),1),(C([Q(0),Q(-i,3)]),2)]
    run("nonconjugate-"+str(i),make(roots,C([2,3])),7,roots)
z=C([1,1]);q=C([1+Q(1,1<<32),1-Q(1,1<<32)])
r=[(z,2),(q,1)]
run("complex-cluster-32-bit",make(r),34,r)
r=[(C([1,0]),32),(C([0,-1]),32)]
run("degree-64-repeated",make(r),8,r)
run("x5-minus-i",poly([[0,-1],0,0,0,0,1]),6,unit=True)
p=poly([-1]+[0]*19+[1]);run("degree-20-distinct",p,4,unit=True)
out={"cases":len(rows),"distinct_roots":sum(r["distinct_roots"] for r in rows),"multiplicity_sum":sum(r["multiplicity_sum"] for r in rows),"corrupted_certificates_rejected":2*len(rows),"max_degree":max(r["degree"] for r in rows),"max_distinct":max(r["distinct_roots"] for r in rows),"rows":rows}
out["native_table_lookups"]=NATIVE.lookups if NATIVE is not None else 0
open("gaussian-test-receipt.json","w").write(json.dumps(out,indent=2)+"\n");print("RESULT "+json.dumps({k:v for k,v in out.items() if k!="rows"}),flush=True)

