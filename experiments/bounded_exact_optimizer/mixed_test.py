import mixed as m,optimizer as o,verify as v,random,json,copy,time,pathlib
from fractions import Fraction as F
from scipy.optimize import milp,Bounds,LinearConstraint
import numpy as np
R=random.Random(49812)
instances=[
 m.make([3,2],[[2,3]],[5],[[0,2],[0,3]],[True,False]),
 m.make([1,1],[[1,1]],[-1],[[0,2],[0,2]],[True,False]),
 m.make(['1/2','-1/3'],[[1,-1]],[1],[[-1,2],['-1/2','3/2']],[True,False]),
]
for q in range(24):
 n=R.choice([2,3,4]);bounds=[[-1,2]]*n;I=[True]+[False]*(n-1)
 if n==4:I[1]=True
 A=[[str(F(R.randint(-3,5),R.randint(1,3))) for i in range(n)] for j in range(3)]
 b=[str(F(R.randint(-5,9),R.randint(1,3))) for j in A]
 c=[str(F(R.randint(-5,7),R.randint(1,3))) for j in I]
 instances.append(m.make(c,A,b,bounds,I))
out=[];neg=0
for idx,mm in enumerate(instances):
 t=time.monotonic();r=m.solve(mm);dt=time.monotonic()-t;t=time.monotonic();assert m.verify(mm,r);vt=time.monotonic()-t
 t=time.monotonic();res=milp(-np.array(mm['c'],dtype=float),integrality=np.array(mm['integer'],dtype=int),bounds=Bounds(*np.array(mm['bounds'],dtype=float).T),constraints=LinearConstraint(np.array(mm['A'],dtype=float),-np.inf,np.array(mm['b'],dtype=float)),options={'time_limit':5,'mip_rel_gap':0});ht=time.monotonic()-t
 if r['status']=='optimal':assert res.status==0 and abs(-res.fun-float(r['objective']))<1e-8
 else:assert res.status==2
 wrong=copy.deepcopy(r);wrong['proof'].pop()
 try:m.verify(mm,wrong);raise RuntimeError("accepted missing partition")
 except v.Rejected:neg+=1
 out.append(dict(case=idx,status=r['status'],objective=r.get('objective'),integer_assignments=len(r['proof']),solve_s=dt,verify_s=vt,highs_s=ht,example_certificate=r if idx<3 else None))
pathlib.Path('MIXED_RESULTS.json').write_text(json.dumps(dict(rows=out,negative_controls=neg),default=str,indent=2));print(len(out),neg,[(x['case'],x['status'],str(x['objective'])) for x in out[:3]])
