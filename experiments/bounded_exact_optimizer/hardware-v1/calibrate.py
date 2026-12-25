"""Machine-specific bounded solver and verification cost model. Not a cross-host speed estimate."""
import sys,pathlib,os,platform,json,hashlib,time,math,statistics,random
sys.path.insert(0,'..')
import optimizer as O,verify as V,fast_cut_verify as FV
_here=os.getcwd();os.chdir("..")
try: import native_oracle as N
finally: os.chdir(_here)
import numpy as np
from scipy.optimize import nnls
P=pathlib.Path('.')
# Frozen independent calibration/interval/heldout geometry, no performance-derived tuning.
DP_TRAIN=[(n,w,t) for n,w,t in [(8,16,16),(12,32,16),(20,16,48),(16,64,48),(28,48,64),(10,96,64),(32,96,96),(20,128,100),(36,160,120),(24,200,180),(36,204,185),(12,204,185)]]
DP_INTERVAL=[(10,24,24),(24,70,56),(32,110,140),(18,180,156)]
DP_TEST=[(9,22,18),(16,44,32),(24,72,72),(33,115,90),(28,150,160),(35,196,182),(40,250,220)]
CUT_TRAIN=[(n,k,d) for n,k,d in [(8,3,.20),(10,4,.45),(12,6,.28),(14,6,.55),(16,7,.25),(16,8,.55),(18,8,.30),(18,9,.65),(20,9,.23),(20,10,.42),(19,7,.46),(17,5,.35)]]
CUT_INTERVAL=[(9,4,.30),(13,5,.45),(17,8,.40),(20,8,.5)]
CUT_TEST=[(10,3,.28),(12,5,.50),(15,7,.35),(18,7,.47),(19,9,.33),(20,10,.60),(22,11,.5)]
def system():
 info={}
 for ln in pathlib.Path('/proc/cpuinfo').read_text().splitlines():
  if not ln.strip():break
  k,_,val=ln.partition(':')
  if k.strip() in ('vendor_id','cpu family','model','model name','stepping','flags','cache size','cpu MHz','bogomips'):info[k.strip()]=val.strip()
 stable={k:v for k,v in info.items() if k not in ('cpu MHz','bogomips')}
 stable['machine']=platform.machine();stable['kernel']=platform.release()
 stable['cpu.max']=pathlib.Path('/sys/fs/cgroup/cpu.max').read_text().strip() if pathlib.Path('/sys/fs/cgroup/cpu.max').exists() else 'unknown'
 stable['mem.max']=pathlib.Path('/sys/fs/cgroup/memory.max').read_text().strip() if pathlib.Path('/sys/fs/cgroup/memory.max').exists() else 'unknown'
 caches={}
 for i in range(5):
  p=pathlib.Path(f'/sys/devices/system/cpu/cpu8/cache/index{i}')
  if p.exists():caches[str(i)]={k:(p/k).read_text().strip() for k in ['level','type','size','coherency_line_size'] if (p/k).exists()}
 stable['cache']=caches
 ident=hashlib.sha256(json.dumps(stable,sort_keys=True).encode()).hexdigest()
 clocks={k:info[k] for k in ('cpu MHz','bogomips') if k in info}
 return dict(fingerprint=ident,hardware=stable,reported_clock=clocks,affinity=sorted(os.sched_getaffinity(0)),power_state='virtualized frequency unspecified; not measured cycle count',clock='monotonic wall + process CPU clock separate')
def dp_features(m):
 n=len(m['c']);w,t=m['b'];cells=(w+1)*(t+1)
 visits=sum((w-a+1)*(t-b+1) for a,b in zip(*m['A']) if a<=w and b<=t)
 # Native val source/dest reads >=16B per transition, conditional mask read/stores <=24B additional.
 # Initial/final scan logical bytes, not memory controller traffic.
 return dict(items=n,capacity_w=w,capacity_t=t,workspace_bytes=cells*16,transitions=visits,cells=cells,verify_full_cell_copies=n*cells,logical_bytes_min=16*visits+16*cells,logical_bytes_max=40*visits+24*cells)
def cut_features(n,k,E):
 bits=n-1;masks=1<<bits;subsets=math.comb(bits,k);edge=len(E)
 return dict(vertices=n,ones=k,edges=edge,masks=masks,popcount_steps=bits*(1<<(bits-1)),scored_subsets=subsets,edge_terms=subsets*edge,packed_edge_logical_bytes=6*edge*subsets,verify_bit_matrix_cells=masks*n,verify_selected_edge_cells=subsets*edge)
def make_dp(g,seed):
 n,w,t=g;R=random.Random(seed);c=[R.randint(1,80) for _ in range(n)]
 a=[[R.randint(0,min(35,w)) for _ in range(n)],[R.randint(0,min(29,t)) for _ in range(n)]]
 return O.model(c,a,[w,t],[[0,1]]*n,'binary')
def make_cut(g,seed):
 n,k,density=g;R=random.Random(seed)
 E=[(i,j,R.randint(1,20)) for i in range(n) for j in range(i+1,n) if j==i+1 or R.random()<density]
 return O.balanced_cut(n,E,k,True),E
def measurement(native,kind,g,seed,split):
 if kind=='dp':
  m=make_dp(g,seed);f=dp_features(m);ref=O.dp(m);req=N.dp_req(m)
  check=lambda r:V.verify(m,r)
 else:
  m,E=make_cut(g,seed);n,k,_=g;f=cut_features(n,k,E)
  # exact native candidate followed by independent exhaustive verifier, first
  # result not used as hidden answer or fit target.
  req=N.cut_req(n,E,k);first=native.call(req);ref=dict(status='optimal',objective=first[0],x=[(first[1]>>i)&1 for i in range(n)],certificate={'balanced_enumeration':first[2]})
  check=lambda r:FV.verify_cut(m,r,E,k,True)
 # Fixed number of samples; actual independent check each time.
 solve=[];verify=[];vcpu=[];total=[];expected=ref['objective']
 for i in range(5):
  start=time.monotonic();x=native.call(req);mid=time.monotonic();assert isinstance(x,tuple) and x[0]==expected
  r=dict(ref);r['x']=[(x[1]>>i)&1 for i in range(len(m['c']))]
  assert x[2]==(ref['states'] if kind=='dp' else ref['certificate']['balanced_enumeration'])
  cs=time.process_time();assert check(r);ce=time.process_time();end=time.monotonic()
  solve.append(mid-start);verify.append(end-mid);vcpu.append(ce-cs);total.append(end-start)
 return dict(algorithm=kind,geometry=g,seed=seed,split=split,features=f,objective=expected,solve_median_s=statistics.median(solve),verify_median_s=statistics.median(verify),verify_cpu_median_s=statistics.median(vcpu),total_median_s=statistics.median(total),samples={'solve':solve,'verify':verify,'total':total})
FEATURES={
 ('dp','solve'):['transitions','cells'],
 ('dp','verify'):['verify_full_cell_copies','transitions'],
 ('cut','solve'):['popcount_steps','edge_terms'],
 ('cut','verify'):['verify_bit_matrix_cells','verify_selected_edge_cells'],
}
DOMAIN={'dp':['items','capacity_w','capacity_t'],'cut':['vertices','ones','edges']}
def vector(row,keys):return np.array([1.0]+[row['features'][k]/1e6 for k in keys],dtype=float)
def fit(rows,algorithm,target,identity):
 tr=[r for r in rows if r['algorithm']==algorithm and r['split']=='train']
 cal=[r for r in rows if r['algorithm']==algorithm and r['split']=='interval']
 keys=FEATURES[(algorithm,target)];X=np.array([vector(r,keys) for r in tr]);y=np.array([r[target+'_median_s'] for r in tr]);coef,res=nnls(X,y)
 d={k:[min(r['features'][k] for r in tr),max(r['features'][k] for r in tr)] for k in DOMAIN[algorithm]}
 # maximum multiplicative residual in the separate interval split, no distribution
 # guarantee. Minimum interval scale 1.15 to reflect short host timer noise.
 pred=lambda row:max(1e-6,float(vector(row,keys)@coef))
 factor=max([1.15]+[max(r[target+'_median_s']/pred(r),pred(r)/r[target+'_median_s']) for r in cal])
 return dict(algorithm=algorithm,target=target,fingerprint=identity,features=keys,coefficients_s=[float(x) for x in coef],domain=d,train_count=len(tr),interval_count=len(cal),calibration_error_factor=factor,train_residual_l2=float(res),notes='nonnegative empirical cost fit; coefficients not physical bandwidth and uncertainty is calibrated range not guaranteed')
def predict(model,row,identity):
 if identity!=model['fingerprint']:return dict(status='abstain',reason='unqualified machine')
 if row['algorithm']!=model['algorithm']:return dict(status='abstain',reason='algorithm')
 if any(not a<=row['features'][k]<=b for k,(a,b) in model['domain'].items()):return dict(status='abstain',reason='outside calibration geometry')
 raw=float(vector(row,model['features'])@np.asarray(model['coefficients_s']))
 if not math.isfinite(raw) or raw<=0:return dict(status='abstain',reason='invalid fit')
 f=model['calibration_error_factor'];return dict(status='estimate',seconds=raw,lower_s=raw/f,upper_s=raw*f)
def main():
 info=system();assert info['affinity']==[8]
 native=N.Native('../native-dev/exact-opt');rows=[]
 for algo,lst in [('dp',[DP_TRAIN,DP_INTERVAL,DP_TEST]),('cut',[CUT_TRAIN,CUT_INTERVAL,CUT_TEST])]:
  for split,geoms in zip(['train','interval','test'],lst):
   for i,g in enumerate(geoms):
    # Deliberately out-of-domain test must abstain without expensive execution.
    # Geometry receipt is retained; no fabricated time.
    if split=='test' and i==len(geoms)-1:
     if algo=='dp':features=dp_features(make_dp(g,991701))
     else:
      mm,E=make_cut(g,991701);features=cut_features(g[0],g[1],E)
     rows.append(dict(algorithm=algo,geometry=g,split='out_of_domain',features=features));continue
    r=measurement(native,algo,g,2026122500+{'train':0,'interval':100,'test':200}[split]+i+(500 if algo=='cut' else 0),split)
    rows.append(r);print(algo,split,g,r['total_median_s'],flush=True)
 native.close()
 fits=[fit(rows,a,t,info['fingerprint']) for a in ['dp','cut'] for t in ['solve','verify']]
 predictions=[]
 for r in rows:
  if r['split'] not in ('test','out_of_domain'):continue
  for m in fits:
   if m['algorithm']!=r['algorithm']:continue
   p=predict(m,r,info['fingerprint']);a=r.get(m['target']+'_median_s')
   predictions.append(dict(algorithm=r['algorithm'],target=m['target'],geometry=r['geometry'],actual_s=a,**p,covered=(p['lower_s']<=a<=p['upper_s']) if a is not None and p['status']=='estimate' else None,absolute_relative_error=abs(p['seconds']/a-1) if a is not None and p['status']=='estimate' else None))
 assert all(p['status']=='abstain' for p in predictions if p['actual_s'] is None)
 neg=[predict(fits[0],rows[0],'unknown'),predict(fits[0],next(r for r in rows if r['algorithm']=='cut'),info['fingerprint'])]
 assert all(q['status']=='abstain' for q in neg)
 P.joinpath('HARDWARE_RESULTS.json').write_text(json.dumps(dict(machine=info,rows=rows,models=fits,predictions=predictions,negative_controls=neg),indent=2))
 print('done',len(rows),len(predictions),flush=True)
if __name__=='__main__':main()
