import optimizer as o,verify as v,random,copy,pathlib,time,json,hashlib,resource,math,sys
from fractions import Fraction as F
from itertools import product
import numpy as np
from scipy.optimize import milp, linprog,Bounds,LinearConstraint
P=pathlib.Path('.');rng=random.Random(20261225)
def record(x):
 if isinstance(x,F):return str(x)
 raise TypeError(str(type(x)))
def brute(m):
 best=None;bx=None
 for x in product(*[range(l,u+1) for l,u in m['bounds']]):
  if o.feasible(m,x):
   y=o.obj(m,x)
   if best is None or y>best:best=y;bx=x
 return best,bx
def scipy_int(m):
 n=len(m['c']);c=list(m['c']);A=[list(r) for r in m['A']];b=list(m['b']);bounds=list(m['bounds'])
 # Binary QUBO product linearization, exact feasible integer witness checked after solve
 for i,j,q in m['q']:
  k=len(c);c.append(q);bounds.append((0,1))
  for row in A:row.append(0)
  a=[0]*len(c);a[k]=1;a[i]=-1;A.append(a);b.append(0)
  a=[0]*len(c);a[k]=1;a[j]=-1;A.append(a);b.append(0)
  a=[0]*len(c);a[k]=-1;a[i]=1;a[j]=1;A.append(a);b.append(1)
 # bounded solve, no assertion from float status alone
 t=time.monotonic();res=milp(-np.array(c,dtype=float),integrality=np.ones(len(c)),bounds=Bounds(*np.array(bounds).T),constraints=LinearConstraint(np.array(A),-np.inf,np.array(b)) if A else None,options={'time_limit':5.0,'mip_rel_gap':0.0});dt=time.monotonic()-t
 if res.status==2:return dict(status='reported_infeasible',seconds=dt)
 if res.status!=0:return dict(status=int(res.status),seconds=dt)
 x=[int(round(k)) for k in res.x[:n]];assert o.feasible(m,x)
 return dict(status='optimal',objective=o.obj(m,x),seconds=dt)
def reject(fn):
 try:fn()
 except (ValueError,RuntimeError,AssertionError,TypeError,KeyError):return True
 return False
rows=[];neg=0;timings=[];model_file=P/'orion_public_36bin.lp';raw=model_file.read_bytes()
assert hashlib.sha256(raw).hexdigest()=='5557503733ba1f6bc5e029d6775d18292581d8a8b93b4245e568ba2986157d4b'
m=o.parse_binary_lp(raw.decode())
items=[(rng.randint(10,80),rng.randint(4,35),rng.randint(3,29)) for i in range(36)]
assert m['c']==[p for p,w,t in items] and m['A']==[[w for p,w,t in items],[t for p,w,t in items]]
t=time.monotonic();r=o.dp(m);s=time.monotonic()-t;t=time.monotonic();assert v.verify(m,r);vs=time.monotonic()-t
h=scipy_int(m);assert h['objective']==r['objective']==810 and r['states']==23187
rows.append(dict(case='orion_36bin',solver='exact_resource_dp',seconds=s,verify_seconds=vs,result=r,highs=h))
# Frozen independent balance-cut fixture; exact JS LCG 32-bit recurrence.
seed=20261225
def rand():
 global seed
 seed=(seed*1664525+1013904223)&0xffffffff;return seed/4294967296
E=[]
for i in range(20):
 for j in range(i+1,20):
  if j==i+1 or (i==0 and j==19) or rand()<.32:E.append((i,j,1+math.floor(rand()*20)))
assert len(E)==81
m2=o.balanced_cut(20,E,10,True)
t=time.monotonic();r2=o.cut_exact(20,E,10,True);s=time.monotonic()-t;t=time.monotonic();assert v.verify(m2,r2,E,10,True);vs=time.monotonic()-t
h=scipy_int(m2);assert r2['objective']==627 and r2['subsets']==92378
if h['status']=='optimal':assert h['objective']==627
rows.append(dict(case='orion_20cut',solver='exact_balanced_qubo_enumeration',seconds=s,verify_seconds=vs,result=r2,highs=h,edges=E))
# Fresh deterministic bounded controls independent of public reference fixtures.
R=random.Random(482913)
for q in range(48):
 n=R.randint(3,8);A=[[R.randint(-4,5) for _ in range(n)] for _ in range(R.randint(1,4))];b=[R.randint(-5,14) for _ in A];c=[R.randint(-9,12) for _ in range(n)]
 bounds=[[R.randint(-1,0),R.randint(1,2)] for _ in range(n)]
 mm=o.model(c,A,b,bounds,'integer');t=time.monotonic();rr=o.bb(mm);d=time.monotonic()-t
 assert v.verify(mm,rr);best,_=brute(mm);assert rr.get('objective')==best
 if q<12:
  hh=scipy_int(mm);assert hh['status']=='reported_infeasible' if best is None else hh['objective']==best
 rows.append(dict(case=f'integer_{q}',seconds=d,status=rr['status'],objective=rr.get('objective'),nodes=rr['nodes']))
 # Wrong reported objective for every feasible case, reject.
 if best is not None:
  z=copy.deepcopy(rr);z['objective']+=1;assert reject(lambda:v.verify(mm,z));neg+=1
for q in range(32):
 n=R.randint(4,10);E2=[(i,j,R.randint(1,15)) for i in range(n) for j in range(i+1,n) if R.random()<.45]
 k=n//2;mm=o.balanced_cut(n,E2,k,True);t=time.monotonic();rr=o.bb(mm);d=time.monotonic()-t
 assert v.verify(mm,rr);a=o.cut_exact(n,E2,k,True);assert v.verify(mm,a,E2,k,True) and a['objective']==rr['objective']==brute(mm)[0]
 rows.append(dict(case=f'cut_{q}',seconds=d,objective=rr['objective'],nodes=rr['nodes'],subsets=a['subsets']))
 # Invalid root split with omitted domain coverage
 z=copy.deepcopy(rr);z['certificate']['tree']=['split',0,0,['leaf',0],['leaf',0]];assert reject(lambda:v.verify(mm,z));neg+=1
for q in range(32):
 n=R.randint(2,3);A=[[R.randint(-6,7) for _ in range(n)] for _ in range(R.randint(1,4))];b=[R.randint(-5,16) for _ in A];c=[R.randint(-6,8) for _ in range(n)]
 m3=o.model(c,A,b,[[-2,3]]*n,'lp');t=time.monotonic();rr=o.lp(m3);d=time.monotonic()-t;assert v.verify(m3,rr)
 t=time.monotonic();hh=linprog(-np.array(c,dtype=float),A_ub=np.array(A),b_ub=np.array(b),bounds=[(-2,3)]*n,method='highs',options={'time_limit':4});hd=time.monotonic()-t
 if rr['status']=='optimal':assert hh.status==0 and abs(-hh.fun-float(rr['objective']))<1e-7
 else:assert hh.status==2
 rows.append(dict(case=f'lp_{q}',seconds=d,highs_seconds=hd,status=rr['status'],objective=rr.get('objective'),bases=rr['bases']))
 z=copy.deepcopy(rr)
 if rr['status']=='optimal':z['certificate']['dual'][0]+=1
 else:z['certificate']['farkas']=[F(0)]*len(rr['certificate']['farkas'])
 assert reject(lambda:v.verify(m3,z));neg+=1
# Explicit negative/zero/infeasible cases.
special=[
 o.model([0,0],[],[],[[0,1],[0,1]],'binary'),
 o.model([-5,-1],[],[],[[0,2],[0,1]],'integer'),
 o.model([1],[[1]],[-1],[[0,1]],'integer'),
 o.model([0],[[1]],[-1],[[0,1]],'lp'),
 o.model([0],[],[],[[-1,2]],'lp'),
 o.model([1,-1],[[1,1]],[1],[[0,1],[0,1]],'qubo',q=[(0,1,-3)])]
for i,mm in enumerate(special):
 rr=o.lp(mm) if mm['kind']=='lp' else o.bb(mm);assert v.verify(mm,rr)
 rows.append(dict(case=f'explicit_{i}',status=rr['status'],objective=rr.get('objective')))
# malformed parser and canonical model; no silent fallthrough
bad=[raw.decode().replace('<= 185','>= 185'),raw.decode().replace('time:','weight:'),raw.decode().replace('60 x01','60 x999'),raw.decode().replace('60 x01','60 x01 * x02'),raw.decode().replace('End','End\nfoo'),raw.decode().replace('x35 x36','x35 x35'),raw.decode().replace('60 x01','60 x01 + 1 x01')]
for s in bad:assert reject(lambda:o.parse_binary_lp(s));neg+=1
for fn in [lambda:o.model([True],[],[],[[0,1]]),lambda:o.model(['1/0'],[],[],[[0,1]]),lambda:o.model([1],[],[],[[2,1]]),lambda:o.model([1],[[1,2]],[0],[[0,1]]),lambda:o.model([1],[],[],[[0,100]]),lambda:o.model([1,1],[],[],[[0,1],[0,1]],'qubo',q=[(0,0,1)])]:
 assert reject(fn);neg+=1
# incorrect DP result/state count and cut count controls
z=copy.deepcopy(r);z['objective']+=1;assert reject(lambda:v.verify(m,z));neg+=1
z=copy.deepcopy(r);z['certificate']['layer_state_counts'][-1]+=1;assert reject(lambda:v.verify(m,z));neg+=1
z=copy.deepcopy(r2);z['certificate']['balanced_enumeration']-=1;assert reject(lambda:v.verify(m2,z,E,10,True));neg+=1
out=dict(rows=rows,case_count=len(rows),negative_controls_rejected=neg,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,scipy=__import__('scipy').__version__)
(P/'RESULTS.json').write_text(json.dumps(out,default=record,indent=2));print(json.dumps({'case_count':len(rows),'negative_controls':neg,'peak_rss_kib':out['peak_rss_kib'],'public_cases':rows[:2]},default=record,indent=2))
