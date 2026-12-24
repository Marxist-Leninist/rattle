import ctypes as C,numpy as np,hashlib,json,time,statistics,random,pathlib,os,resource
P=C.POINTER(C.c_float);f=np.float32;ptr=lambda a:a.ctypes.data_as(P)
base=pathlib.Path(os.environ['RATTLE_BASELINE_SO'])
assert hashlib.sha256(base.read_bytes()).hexdigest()=='917999be042799979b08123f19df3bb44a8ae898d9d75c48d24b45d9eb1d1321'
paths=[base,pathlib.Path('librattle_factor.so').resolve()]
funcs=[]
for p in paths:
 u=C.CDLL(str(p)).factor_update;u.argtypes=[P]*6+[C.c_uint64]*2+[C.c_float]*7;u.restype=C.c_uint64;funcs.append(u)
def initial(nr,nc,seed):
 rng=np.random.default_rng(seed);p=rng.normal(0,.03,(nr,nc)).astype(f);g=rng.normal(0,.05,p.shape).astype(f)
 return [p,g,np.zeros_like(p),np.zeros(nr,f),np.zeros(nc,f),np.zeros(nc,f)]
sc=[.003,.01,.9,.999,.1,.001,1e-8]
def hashall(a):return [hashlib.sha256(memoryview(x).cast('B')).hexdigest() for x in a]
controls=0
for idx in range(5):
 for pos in (0,-1):
  for value in (float('nan'),float('inf'),-float('inf')):
   a=initial(7,13,123);a[idx].flat[pos]=value;h=hashall(a)
   assert funcs[1](*[ptr(x) for x in a],7,13,*sc)==0 and hashall(a)==h,(idx,pos,value);controls+=1
for idx in (3,4):
 a=initial(7,13,123);a[idx].flat[-1]=-1;h=hashall(a)
 assert funcs[1](*[ptr(x) for x in a],7,13,*sc)==0 and hashall(a)==h;controls+=1
for idx in range(7):
 for value in (float('nan'),float('inf'),-float('inf')):
  a=initial(7,13,123);h=hashall(a);q=sc.copy();q[idx]=value
  assert funcs[1](*[ptr(x) for x in a],7,13,*q)==0 and hashall(a)==h;controls+=1
# Scratch starts uninitialized from the caller's perspective; complete overwrite expected.
a=initial(7,13,123);a[-1].fill(float('nan'));b=[x.copy() for x in a];assert funcs[0](*[ptr(x) for x in a],7,13,*sc)==91;assert funcs[1](*[ptr(x) for x in b],7,13,*sc)==91 and hashall(a)==hashall(b)
# Both variants perform equivalent actual preflight for the fixed finite scalar schedule.
def check(a):
 assert np.isfinite(a[0]).all() and np.isfinite(a[1]).all() and np.isfinite(a[2]).all()
 assert np.isfinite(a[3]).all() and np.isfinite(a[4]).all() and (a[3]>=0).all() and (a[4]>=0).all()
rows=[]
for nr,nc,reps in [(16,256,100),(128,32,100),(16,512,100),(64,128,100),(128,64,100),(32,512,80),(128,128,80),(256,64,80),(128,256,60),(256,128,60)]:
 trials=[];words=0
 for trial in range(7):
  assert int(next(x.split()[1] for x in open('/proc/meminfo') if x.startswith('MemAvailable:')))>=8388608 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<990000
  orig=initial(nr,nc,27501+trial);order=[0,1];random.Random(56721+trial).shuffle(order);out={}
  scalars=[[float(f(x)) for x in (.003,.01,.9,.999,1-.9**t,1-.999**t,1e-8)] for t in range(1,reps+3)]
  for arm in order:
   a=[x.copy() for x in orig];args=[ptr(x) for x in a]
   for q in scalars[:2]:
    if arm==0:check(a)
    assert funcs[arm](*args,nr,nc,*q)==nr*nc
   wall=time.perf_counter();cpu=time.process_time()
   for q in scalars[2:]:
    if arm==0:check(a)
    assert funcs[arm](*args,nr,nc,*q)==nr*nc
   ws=(time.perf_counter()-wall)/reps;cs=(time.process_time()-cpu)/reps
   out[arm]={'wall_s':ws,'cpu_s':cs,'hashes':hashall(a)}
   del a,args
  assert out[0]['hashes']==out[1]['hashes'];words+=sum(x.size for x in orig)
  trials.append(dict(order=order,arms={k:{z:v[z] for z in ('wall_s','cpu_s')} for k,v in out.items()},exact=True))
 row=dict(rows=nr,cols=nc,exact_words=words,trials=trials,median_cpu_speedup=statistics.median(t['arms'][0]['cpu_s']/t['arms'][1]['cpu_s'] for t in trials),median_wall_speedup=statistics.median(t['arms'][0]['wall_s']/t['arms'][1]['wall_s'] for t in trials),cpu_wins=sum(t['arms'][0]['cpu_s']>t['arms'][1]['cpu_s'] for t in trials))
 rows.append(row);print(json.dumps(row),flush=True)
print(json.dumps(dict(done=True,bad_cases_unchanged=controls,peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,binary_sha=hashlib.sha256(paths[1].read_bytes()).hexdigest())),flush=True)
