import ctypes as C,numpy as np,hashlib,json,time,statistics,random,pathlib,os,resource
P=C.POINTER(C.c_float);f=np.float32;ptr=lambda a:a.ctypes.data_as(P)
paths=[pathlib.Path(os.environ[s]) for s in ('BASELINE_LIBRARY','HOIST_LIBRARY','FIRSTPASS_LIBRARY')]
pins=['b1abab2915015acd3c6e3421bd13dd49026acc034ac913d81bca2b1074340324','f04aa6823da538a5ecfc60bf3be41a5e568be02b9100e4c7182354bb2bc1c0d2','5d282b3473346b9a0827de636bb9b6a4ba103a0bb8c45a1e1f2a660c65ec3897']
assert [hashlib.sha256(p.read_bytes()).hexdigest() for p in paths]==pins
funcs=[]
for p in paths:
 u=C.CDLL(str(p)).factor_update;u.argtypes=[P]*6+[C.c_uint64]*2+[C.c_float]*7;u.restype=C.c_uint64;funcs.append(u)
rows=[]
for nr,nc,reps in [(32,32,200),(64,64,120),(128,128,64),(256,256,32),(512,512,16),(768,768,12),(1024,1024,8),(1536,1536,6),(2048,2048,4)]:
 runs=[];words=0
 for trial in range(5):
  avail=int(next(x.split()[1] for x in open('/proc/meminfo') if x.startswith('MemAvailable:')))
  assert avail>=8388608 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<990000
  rng=np.random.default_rng(58200+trial);p=rng.normal(0,.03,(nr,nc)).astype(f);g=rng.normal(0,.05,p.shape).astype(f)
  initial=[p,g,np.zeros_like(p),np.zeros(nr,f),np.zeros(nc,f),np.zeros(nc,f)]
  order=list(range(3));random.Random(15423+trial).shuffle(order);out={}
  scalars=[[float(f(x)) for x in (.003,.01,.9,.999,1-.9**it,1-.999**it,1e-8)] for it in range(1,reps+3)]
  for arm in order:
   a=[x.copy() for x in initial];args=[ptr(x) for x in a];u=funcs[arm]
   for sc in scalars[:2]:assert u(*args,nr,nc,*sc)==nr*nc
   wall=time.perf_counter();cpu=time.process_time()
   for sc in scalars[2:]:assert u(*args,nr,nc,*sc)==nr*nc
   ws=(time.perf_counter()-wall)/reps;cs=(time.process_time()-cpu)/reps
   h=[hashlib.sha256(memoryview(x).cast('B')).hexdigest() for x in a]
   out[arm]={'wall_s':ws,'cpu_s':cs,'hashes':h}
   del a,args
  for arm in (1,2):assert out[arm]['hashes']==out[0]['hashes'];words+=sum(x.size for x in initial)
  runs.append({'trial':trial,'order':order,'arms':{k:{z:v[z] for z in ('wall_s','cpu_s')} for k,v in out.items()},'equal':True})
 row=dict(rows=nr,cols=nc,logical_bytes=24*nr*nc,footprint_bytes=12*nr*nc+4*nr+8*nc,exact_words=words,runs=runs,median_wall_speedup=[statistics.median(r['arms'][0]['wall_s']/r['arms'][a]['wall_s'] for r in runs) for a in (1,2)],median_cpu_speedup=[statistics.median(r['arms'][0]['cpu_s']/r['arms'][a]['cpu_s'] for r in runs) for a in (1,2)])
 rows.append(row);print(json.dumps(row),flush=True)
print(json.dumps({'done':True,'binary_pins':pins,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'sched_affinity':list(os.sched_getaffinity(0))}),flush=True)
