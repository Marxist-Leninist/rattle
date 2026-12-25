"""Fresh CPU-service-time calibration; previous wall-time model remains a negative result."""
import sys,os,pathlib,time,json,math,statistics,random,importlib.util
sys.path.insert(0,'..')
# Reuse only equations/features, not prior held-out labels.
spec=importlib.util.spec_from_file_location('v1','../hardware-v1/calibrate.py');H=importlib.util.module_from_spec(spec);spec.loader.exec_module(H)
import numpy as np
from scipy.optimize import nnls
DP=[[ (10,28,20),(18,40,32),(12,55,45),(20,72,60),(28,80,84),(36,100,96),(16,128,110),(25,144,128),(32,164,140),(30,190,160),(38,208,190),(22,224,200)],
[(12,34,26),(22,68,58),(34,120,104),(26,178,174)],
[(14,48,30),(25,75,67),(30,112,94),(31,148,120),(36,182,165),(35,212,188),(40,270,220)]]
CUT=[[(10,5,.32),(11,4,.45),(12,5,.25),(13,6,.40),(14,7,.31),(15,6,.52),(16,8,.29),(17,7,.40),(18,8,.50),(19,9,.29),(20,10,.36),(20,9,.63)],
[(11,5,.28),(14,6,.50),(17,8,.52),(19,8,.40)],
[(12,6,.42),(15,7,.28),(16,7,.38),(18,9,.42),(19,9,.48),(20,10,.51),(22,11,.5)]]
def ticks(pid):
 s=pathlib.Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
 return int(s[11])+int(s[12])
CLK=os.sysconf('SC_CLK_TCK')
def measurement(native,kind,g,seed,split):
 if kind=='dp':
  m=H.make_dp(g,seed);f=H.dp_features(m);ref=H.O.dp(m);req=H.N.dp_req(m);check=lambda r:H.V.verify(m,r)
  rough=0.015*f['transitions']/1e6+.025*f['cells']/1e6
  vr=.014*f['verify_full_cell_copies']/1e6
 else:
  m,E=H.make_cut(g,seed);n,k,_=g;f=H.cut_features(n,k,E);req=H.N.cut_req(n,E,k);first=native.call(req);ref=dict(status='optimal',objective=first[0],x=[(first[1]>>i)&1 for i in range(n)],certificate={'balanced_enumeration':first[2]})
  check=lambda r:H.FV.verify_cut(m,r,E,k,True)
  rough=.0014*f['popcount_steps']/1e6+.0178*f['edge_terms']/1e6;vr=.01*f['verify_bit_matrix_cells']/1e6+.006*f['verify_selected_edge_cells']/1e6
 # These fixed batch-size equations target service time, rather than measuring
 # tiny tasks one at a time; not adapted to actual heldout observations.
 reps=max(5,min(256,math.ceil(.18/max(.0002,rough))))
 vreps=max(3,min(64,math.ceil(.12/max(.0005,vr))))
 pid=native.p.pid;wall=[];cpu=[];quant=[];ver=[];vwall=[]
 witness=None
 for rep in range(3):
  t=time.monotonic();start=ticks(pid)
  for i in range(reps):
   x=native.call(req);assert x[0]==ref['objective'] and x[2]==(ref['states'] if kind=='dp' else ref['certificate']['balanced_enumeration'])
   witness=x
  finish=ticks(pid);end=time.monotonic();dt=finish-start
  wall.append((end-t)/reps);cpu.append(dt/CLK/reps);quant.append(dt)
  r=dict(ref);r['x']=[(witness[1]>>i)&1 for i in range(len(m['c']))]
  st=time.process_time_ns();wt=time.monotonic()
  for i in range(vreps):assert check(r)
  ver.append((time.process_time_ns()-st)/1e9/vreps);vwall.append((time.monotonic()-wt)/vreps)
 return dict(algorithm=kind,geometry=g,seed=seed,split=split,features=f,objective=ref['objective'],solver_reps=reps,verifier_reps=vreps,solver_ticks=quant,solver_quantized_ok=min(quant)>=5,solve_cpu_median_s=statistics.median(cpu),solve_wall_median_s=statistics.median(wall),verify_cpu_median_s=statistics.median(ver),verify_wall_median_s=statistics.median(vwall),samples={'solver_cpu':cpu,'solver_wall':wall,'verify_cpu':ver,'verify_wall':vwall})
def fit(rows,algo,kind,fp):
 ykey=kind+'_cpu_median_s'
 valid=lambda r:r['algorithm']==algo and (kind!='solve' or r['solver_quantized_ok'])
 tr=[r for r in rows if r['split']=='train' and valid(r)]
 cal=[r for r in rows if r['split']=='interval' and valid(r)]
 keys=H.FEATURES[(algo,kind)]
 X=np.array([H.vector(r,keys) for r in tr]);y=np.array([r[ykey] for r in tr])
 # NNLS weighted by 1/observed service time, limits concentration on largest case.
 coeff,_=nnls(X/y[:,None],np.ones(len(y)))
 pred=lambda row:max(1e-8,float(H.vector(row,keys)@coeff))
 factor=max([1.15]+[max(r[ykey]/pred(r),pred(r)/r[ykey]) for r in cal])
 d={k:[min(r['features'][k] for r in tr),max(r['features'][k] for r in tr)] for k in H.DOMAIN[algo]}
 return dict(algorithm=algo,target=kind,fingerprint=fp,features=keys,coefficients_s=[float(x) for x in coeff],domain=d,train_count=len(tr),interval_count=len(cal),calibration_error_factor=factor,valid_for='CPU service time only; wall depends on scheduler and process framing')
def main():
 hw=H.system();assert hw['affinity']==[8]
 native=H.N.Native('../native-dev/exact-opt');rows=[]
 for algo,groups in [('dp',DP),('cut',CUT)]:
  for split,gs in zip(['train','interval','test'],groups):
   for i,g in enumerate(gs):
    if split=='test' and i==len(gs)-1:
     if algo=='dp':f=H.dp_features(H.make_dp(g,48517))
     else:mm,e=H.make_cut(g,48517);f=H.cut_features(g[0],g[1],e)
     rows.append(dict(algorithm=algo,geometry=g,features=f,split='out_of_domain'));continue
    r=measurement(native,algo,g,98741000+i+{'train':0,'interval':100,'test':200}[split]+(500 if algo=='cut' else 0),split)
    rows.append(r);print(algo,split,g,r['solve_cpu_median_s'],r['verify_cpu_median_s'],r['solver_ticks'],flush=True)
 native.close()
 models=[fit(rows,a,t,hw['fingerprint']) for a in ['dp','cut'] for t in ['solve','verify']]
 ps=[]
 for r in rows:
  if r['split'] not in ('test','out_of_domain'):continue
  for m in models:
   if m['algorithm']!=r['algorithm']:continue
   k=m['target'];p=H.predict(m,r,hw['fingerprint']);a=r.get(k+'_cpu_median_s')
   if k=='solve' and 'solver_quantized_ok' in r and not r['solver_quantized_ok']:p=dict(status='abstain',reason='insufficient CPU timer resolution')
   ps.append(dict(algorithm=r['algorithm'],target=k,geometry=r['geometry'],actual_cpu_s=a,**p,covered=(p['lower_s']<=a<=p['upper_s']) if p['status']=='estimate' else None,relative_error=abs(p['seconds']/a-1) if p['status']=='estimate' and a else None))
 assert all(x['status']=='abstain' for x in ps if x['actual_cpu_s'] is None)
 neg=[H.predict(models[0],rows[0],'unknown machine'),H.predict(models[0],next(x for x in rows if x['algorithm']=='cut'),hw['fingerprint'])]
 assert all(p['status']=='abstain' for p in neg)
 decisions=[]
 for m in models:
  p=[x for x in ps if x['algorithm']==m['algorithm'] and x['target']==m['target'] and x['status']=='estimate']
  med=statistics.median(x['relative_error'] for x in p);cov=sum(x['covered'] for x in p);worst=max(x['relative_error'] for x in p)
  # No promotion unless ≥4 actual cases, median <=25%, max<=100%, >=80% empirical coverage, interval factor <=3.
  passed=len(p)>=4 and med<=.25 and worst<=1 and cov/len(p)>=.8 and m['calibration_error_factor']<=3
  decisions.append(dict(algorithm=m['algorithm'],target=m['target'],count=len(p),median_relative_error=med,worst_relative_error=worst,coverage=cov,interval_factor=m['calibration_error_factor'],passed=passed))
 pathlib.Path('CPU_CALIBRATION_RESULTS.json').write_text(json.dumps(dict(machine=hw,clock_ticks_per_second=CLK,rows=rows,models=models,predictions=ps,negative_controls=neg,qualification=decisions),indent=2));print(decisions,flush=True)
if __name__=='__main__':main()
