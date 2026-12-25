from fractions import Fraction as F
import random
from budgeted_mixture import plan,orchestrate,validate_schedule,ARMS,CHEAP_CONTROL,LOW_COST_CONTROLS
def mix(rows):
    assert rows and all(len(r)==len(rows[0]) and sum(r)==1 and min(r)>=0 for r in rows)
    return tuple(sum(r[i] for r in rows)/len(rows) for i in range(len(rows[0])))
def nucleus(p,top):
    order=sorted(range(len(p)),key=lambda i:(-p[i],i))
    before=F(0);kept=[F(0)]*len(p)
    for i in order:
        if before<=top:kept[i]=p[i]
        before+=p[i]
    z=sum(kept);return tuple(v/z for v in kept)
def schedule(k):
    if k==1:return [10.,0.]
    return [10.0*(1-i/(k-1))+0.02*i/(k-1) for i in range(k-1)]+[0.02,0.]
schedules={k:schedule(k) for _,k in ARMS+LOW_COST_CONTROLS}
q3=(F(7,10),F(1,100),F(29,100));q4=(F(1,100),F(3,5),F(39,100))
m=mix([q3,q4]);geom=[q3[i]*q4[i] for i in range(3)]
assert max(range(3),key=lambda i:m[i])==0 and max(range(3),key=lambda i:geom[i])==2
r3=(F(9,10),F(1,10));r4=(F(2,5),F(3,5))
assert nucleus(mix([r3,r4]),F(3,4)) != mix([nucleus(r3,F(3,4)),nucleus(r4,F(3,4))])
rng=random.Random(2901);cases=0
for i in range(160):
    rows=[]
    for j in range(1+i%4):
        a=[rng.randint(1,90) for _ in range(2+i%7)];z=sum(a);rows.append(tuple(F(x,z) for x in a))
    m=mix(rows)
    assert sum(m)==1 and all(x>0 for x in m)
    for t in range(len(m)):assert m[t]==sum(F(1,len(rows))*r[t] for r in rows)
    for t in (F(1,10),F(1,2),F(9,10),F(1)):assert sum(nucleus(m,t))==1
    cases+=1
for M,K in ARMS+LOW_COST_CONTROLS:
    allseeds=set()
    for step in range(64):
        seen=[]
        def fake(sigmas,seed):
            seen.append((len(sigmas)-1,seed));return F(seed)
        def merge(acc,x):return (F(0) if acc is None else acc)+x
        orchestrate(M,K,step,schedules,fake,merge)
        assert tuple(seen)==plan(M,K,step) and sum(k for k,_ in seen)==(K if (M,K) in LOW_COST_CONTROLS else 32)
        assert not set(s for _,s in seen)&allseeds
        allseeds|={s for _,s in seen}
validate_schedule([16.,.02,0.],2,16.,.02)
validate_schedule([16.,0.],1,16.,.02)
bad=0
def invalid(f):
    global bad
    try:f()
    except ValueError:bad+=1;return
    raise AssertionError("invalid accepted")
invalid(lambda:plan(4,32,0));invalid(lambda:plan(1,32,-1));invalid(lambda:plan(1,32,0,-1))
invalid(lambda:validate_schedule([10.,0.02,0.],32))
invalid(lambda:validate_schedule([float("nan")]*33,32))
invalid(lambda:validate_schedule([10.]*(32)+[0.],32))
print("BUDGETED_MIXTURE_ORACLE_PASS",cases,"random normalized rational cases, 640 nucleus checks; arithmetic/geometric rank and truncation distinctions; 320 equal-row routing cases and 256 lower-cost controls;",bad,"malformed rejects; no actual model execution")
