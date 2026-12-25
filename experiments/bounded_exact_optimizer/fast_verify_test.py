import optimizer as O,verify as V,fast_cut_verify as F,native_oracle as N,numpy as np,json,pathlib,time,statistics,random,copy
P=pathlib.Path('.');D=json.loads((P/'RESULTS.json').read_text());E=[tuple(e) for e in D['rows'][1]['edges']];m=O.balanced_cut(20,E,10,True);r=D['rows'][1]['result']
old=[];new=[];full=[]
native=N.Native('./native-dev/exact-opt')
for j in range(9):
 # alternate order to minimize drift
 for k in ([0,1] if j%2==0 else [1,0]):
  t=time.monotonic()
  if k==0:assert V.verify(m,r,E,10,True);old.append(time.monotonic()-t)
  else:assert F.verify_cut(m,r,E,10,True);new.append(time.monotonic()-t)
 t=time.monotonic();p=native.call(N.cut_req(20,E,10));z=dict(r);z['x']=[(p[1]>>i)&1 for i in range(20)];assert p[0]==r['objective'] and p[2]==r['subsets'] and F.verify_cut(m,z,E,10,True);full.append(time.monotonic()-t)
native.close()
R=random.Random(77291);count=0
for q in range(80):
 n=R.randint(2,12);fix=bool(q%2);k=R.randint(0,n-int(fix));ee=[(i,j,R.randint(0,25)) for i in range(n) for j in range(i+1,n) if R.random()<.5];mm=O.balanced_cut(n,ee,k,fix);rr=O.cut_exact(n,ee,k,fix)
 assert V.verify(mm,rr,ee,k,fix) and F.verify_cut(mm,rr,ee,k,fix);count+=1
bad=copy.deepcopy(r);bad['certificate']['balanced_enumeration']+=1
try:F.verify_cut(m,bad,E,10,True);raise RuntimeError("wrong count accepted")
except V.Rejected:pass
out=dict(old_median_s=statistics.median(old),new_median_s=statistics.median(new),native_plus_fast_verify_median_s=statistics.median(full),samples={'old':old,'new':new,'full':full},random_exact=count,wrong_count_rejected=True,physical_scope='host CPU; bounded cut check only')
P.joinpath('FAST_VERIFY_RESULTS.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
