import ctypes as C,numpy as np,hashlib,pathlib as P,json,sys,math,itertools
import calibration as cal
f=np.float32;Ptr=C.POINTER(C.c_float)
def digest(x):return hashlib.sha256(P.Path(x).read_bytes()).hexdigest()
root=P.Path(__import__('os').environ['RATTLE_GUARDED_DIR'])
base=P.Path(__import__('os').environ['RATTLE_BASELINE_SO']);candidate=root/'librattle_factor.so'
assert digest(base)=='917999be042799979b08123f19df3bb44a8ae898d9d75c48d24b45d9eb1d1321'
assert digest(candidate)=='b2344e46d1c066674e2619ebc5368210ded39c6b8465bdd60eaf797322ef987e'
assert digest(root/'calibrated-table.json')=='b4463f919d3c737d3af7a1a38c3a04edd624c7fa3d44d6ecbdac911b50bee7b0'
table=json.loads((root/'calibrated-table.json').read_text());hw=cal.host_key(base,candidate)
assert hw==table['hardware_key']
sel=C.CDLL(str(P.Path('librattle_selector.so').resolve())).select_runtime;sel.argtypes=[C.c_uint64]*5;sel.restype=C.c_uint64
oracle=cal.select_native
cases=0
for a,b,c,d,e in itertools.product((0,1,2,2**64-1),(0,1098,1099,1100,1101,99999,100000,100001,2**64-1),(0,1098,1099,1100,1101,99999,100000,100001,2**64-1),range(9),(0,1,2)):
 want=oracle(a,b,c,d,e) if a<=1 and b<=100000 and c<=100000 and d<=7 and e<=1 else 0
 assert sel(a,b,c,d,e)==want;cases+=1
cal.select_native=sel
arms={}
for name,p in [('baseline',base),('native',candidate)]:
 u=C.CDLL(str(p)).factor_update;u.argtypes=[Ptr]*6+[C.c_uint64]*2+[C.c_float]*7;u.restype=C.c_uint64;arms[name]=u
def sha(a):return [hashlib.sha256(memoryview(x).cast('B')).hexdigest() for x in a]
def update(a,sc,key,force=None):
 p,g,m,r,c,s=a
 if p.ndim!=2:return 0,'invalid'
 nr,nc=p.shape
 if not (1<=nr<=65535 and 1<=nc<=65535 and nr*nc<=1073741824):return 0,'invalid'
 if any(x.dtype!=f or not x.flags.c_contiguous or not x.flags.aligned for x in a):return 0,'invalid'
 if g.shape!=p.shape or m.shape!=p.shape or r.shape!=(nr,) or c.shape!=(nc,) or s.shape!=(nc,):return 0,'invalid'
 if not all(x.flags.writeable for x in (p,m,r,c,s)):return 0,'invalid'
 if len(sc)!=7 or not all(math.isfinite(float(x)) for x in sc):return 0,'invalid'
 lr,decay,b1,b2,c1,c2,eps=sc
 if not (lr>=0 and decay>=0 and 0<=b1<1 and 0<=b2<1 and c1>0 and c2>0 and eps>0):return 0,'invalid'
 mode=force or cal.choice(table,key,nr,nc)
 if mode=='baseline':
  if not all(np.isfinite(x).all() for x in (p,g,m,r,c)) or not (r>=0).all() or not (c>=0).all():return 0,mode
 ret=arms[mode](*[x.ctypes.data_as(Ptr) for x in a],nr,nc,*map(float,sc))
 return ret,mode
def initial(nr,nc,seed):
 u=np.random.default_rng(seed);p=u.normal(0,.03,(nr,nc)).astype(f);g=u.normal(0,.05,p.shape).astype(f)
 return [p,g,np.zeros_like(p),np.zeros(nr,f),np.zeros(nc,f),np.zeros(nc,f)]

import random,time,statistics,resource
shapes=[(1,8,400),(8,64,200),(32,32,200),(64,64,100),(16,256,100),(64,128,100),(128,64,100),(19,65,100),(256,256,40),(384,1024,8),(1024,1024,4)]
for nr,nc,reps in shapes:
 rows=[];words=0
 mode=cal.choice(table,hw,nr,nc)
 for t in range(7):
  assert int(next(x.split()[1] for x in open('/proc/meminfo') if x.startswith('MemAvailable:')))>=8388608
  assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<990000
  a=initial(nr,nc,41001+t);order=[0,1,2];random.Random(51001+t).shuffle(order);out={}
  scs=[[float(f(x)) for x in(.003,.01,.9,.999,1-.9**k,1-.999**k,1e-8)] for k in range(1,reps+3)]
  for arm in order:
   x=[p.copy() for p in a]
   force='baseline' if arm==0 else (None if arm==1 else mode)
   for sc in scs[:2]: assert update(x,sc,hw,force)[0]==nr*nc
   w=time.perf_counter();c=time.process_time()
   for sc in scs[2:]:assert update(x,sc,hw,force)[0]==nr*nc
   out[arm]={'cpu_s':(time.process_time()-c)/reps,'wall_s':(time.perf_counter()-w)/reps,'hashes':sha(x)}
   del x
  for k in(1,2):assert out[k]['hashes']==out[0]['hashes'];words+=sum(x.size for x in a)
  rows.append({'order':order,'arms':{k:{q:v[q] for q in('cpu_s','wall_s')} for k,v in out.items()},'exact':True})
 metrics={}
 for k,name in ((1,'per_call'),(2,'cached')):
  for clock in ('cpu_s','wall_s'):
   z=[r['arms'][0][clock]/r['arms'][k][clock] for r in rows];metrics[name+'_'+clock]={'median':statistics.median(z),'wins':sum(v>1 for v in z),'min':min(z),'max':max(z)}
 print(json.dumps({'rows':nr,'cols':nc,'mode':mode,'exact_words':words,'metrics':metrics,'trials':rows}),flush=True)
print(json.dumps({'done':True,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'native_sha':digest('librattle_selector.so')}),flush=True)
