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
words=0;shapes={}
for key in tuple(table['shapes'])+('19x65',):
 nr,nc=map(int,key.split('x'));modes=set()
 for seed in (31001,31002,31003):
  a=initial(nr,nc,seed);b=[v.copy() for v in a]
  for t in range(1,5):
   sc=[float(f(x)) for x in (.003,.01,.9,.999,1-.9**t,1-.999**t,1e-8)]
   n,mode=update(a,sc,hw);z,_=update(b,sc,hw,force='baseline');assert n==z==nr*nc;modes.add(mode)
  assert sha(a)==sha(b);words+=sum(x.size for x in a)
 assert len(modes)==1;shapes[key]=next(iter(modes))
assert shapes['19x65']=='baseline' and sum(v=='native' for v in shapes.values())==8
sc=[float(f(x)) for x in(.003,.01,.9,.999,.1,.001,1e-8)]
invalid=0
for nr,nc,key in [(1,8,hw),(256,256,hw),(1,8,'wrong-machine')]:
 for idx in range(5):
  for val in (float('nan'),float('inf'),-float('inf')):
   a=initial(nr,nc,1);a[idx].flat[-1]=val;before=sha(a)
   r,mode=update(a,sc,key);assert r==0 and sha(a)==before;invalid+=1
 a=initial(nr,nc,1);a[3][-1]=-1;before=sha(a);r,mode=update(a,sc,key);assert r==0 and sha(a)==before;invalid+=1
a=initial(1,8,1);z,mode=update(a,sc,'wrong-machine');assert z==8 and mode=='baseline'
print(json.dumps(dict(selector_controls=cases,invalid_updates_unchanged=invalid,exact_words=words,shapes=shapes,wrong_machine='baseline',runtime_sha=digest('librattle_selector.so')),indent=2))
