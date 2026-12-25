import pathlib,json,time,statistics,random,native_oracle as N,optimizer as O,verify as V
import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint
P=pathlib.Path('.');R=json.loads((P/'RESULTS.json').read_text());m=O.parse_binary_lp((P/'orion_public_36bin.lp').read_text());E=[tuple(e) for e in R['rows'][1]['edges']];m2=O.balanced_cut(20,E,10,True);refs=[R['rows'][0]['result'],R['rows'][1]['result']]
def scipy_problem(m):
 n=len(m['c']); c=list(m['c']); A=[list(x) for x in m['A']];b=list(m['b']);bounds=list(m['bounds'])
 for i,j,q in m['q']:
  k=len(c);c.append(q);bounds.append([0,1])
  for r in A:r.append(0)
  z=[0]*len(c);z[k]=1;z[i]=-1;A.append(z);b.append(0)
  z=[0]*len(c);z[k]=1;z[j]=-1;A.append(z);b.append(0)
  z=[0]*len(c);z[k]=-1;z[i]=z[j]=1;A.append(z);b.append(1)
 return -np.array(c,dtype=float),Bounds(*np.array(bounds).T),LinearConstraint(np.array(A),-np.inf,np.array(b)),np.ones(len(c))
p=[scipy_problem(m),scipy_problem(m2)];models=[m,m2];kinds=['dp','cut'];requests=[N.dp_req(m),N.cut_req(20,E,10)]
native=N.Native('./native-dev/exact-opt')
rows=[]
for idx in range(2):
 times={'rattle_native_solver':[],'independent_verify':[],'highs_solver':[],'native_plus_verify':[]}
 for j in range(9):
  for k in (['native','highs'] if j%2==0 else ['highs','native']):
   if k=='native':
    r=N.checked(native,requests[idx],models[idx],refs[idx],kinds[idx]);times['rattle_native_solver'].append(r['seconds'])
    cert=dict(refs[idx]);cert['x']=[(r['mask']>>i)&1 for i in range(len(models[idx]['c']))]
    t=time.monotonic();assert V.verify(models[idx],cert,edges=E if idx else None,ones=10 if idx else None);vt=time.monotonic()-t
    times['independent_verify'].append(vt);times['native_plus_verify'].append(r['seconds']+vt)
   else:
    c,bounds,cons,integ=p[idx]
    t=time.monotonic();res=milp(c,integrality=integ,bounds=bounds,constraints=cons,options={'time_limit':5,'mip_rel_gap':0});d=time.monotonic()-t
    assert res.status==0; x=[int(round(x)) for x in res.x[:len(models[idx]['c'])]];assert O.feasible(models[idx],x) and O.obj(models[idx],x)==refs[idx]['objective']
    times['highs_solver'].append(d)
 rows.append(dict(case=['orion_36bin','orion_20cut'][idx],samples=times,medians={k:statistics.median(x) for k,x in times.items()}))
native.close()
P.joinpath('MATCHED_RESULTS.json').write_text(json.dumps(rows,indent=2));print(json.dumps(rows,indent=2))
