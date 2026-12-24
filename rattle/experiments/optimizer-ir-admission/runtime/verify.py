"""Restricted FP32 pointwise graph validation, not generated C/Rattle or machine proof."""
import json, numpy as np, itertools
from pathlib import Path
ir=json.loads(Path('ir.json').read_text()); F=np.float32
ops={'add':np.add,'sub':np.subtract,'mul':np.multiply,'div':np.divide,'sqrt':np.sqrt}
def validate(arr,scalar):
 if set(arr)!=set(ir['inputs']) or set(scalar)!=set(ir['scalars']):raise ValueError('names')
 n=len(arr['p'])
 for k,a in arr.items():
  if type(a) is not np.ndarray or a.dtype!=np.float32 or a.ndim!=1 or len(a)!=n or n<1 or not a.flags.c_contiguous or not a.flags.aligned or not np.isfinite(a).all():raise ValueError('array')
  if k!='g' and not a.flags.writeable:raise ValueError('writable')
 for a,b in itertools.combinations(arr.values(),2):
  if np.shares_memory(a,b):raise ValueError('alias')
 if any(type(v) is not F or not np.isfinite(v) for v in scalar.values()):raise ValueError('scalar')
 if not (scalar['one']==1 and 0<=scalar['b1']<1 and 0<=scalar['b2']<1 and scalar['c1']>0 and scalar['c2']>0 and scalar['eps']>0 and scalar['lr']>=0 and scalar['decay']>=0):raise ValueError('scalar-domain')
def eval_graph(a,s):
 validate(a,s)
 env={k+'@0':v for k,v in a.items()};env.update(s)
 with np.errstate(over='raise',invalid='raise',divide='raise',under='ignore'):
  for q in ir['graph']:
   v=ops[q['op']](*(env[k] for k in q['inputs']),dtype=F)
   if not np.isfinite(v).all():raise ValueError('intermediate')
   env[q['id']]=v
 return {k:env[v] for k,v in ir['outputs'].items()}
def reference(a,s):
 out={k:[] for k in ('m','v','p')}
 for p,g,m,v in zip(a['p'],a['g'],a['m'],a['v']):
  b1,b2,one,lr,decay,c1,c2,eps=(s[k] for k in ('b1','b2','one','lr','decay','c1','c2','eps'))
  m=F(F(b1*m)+F(F(one-b1)*g));v=F(F(b2*v)+F(F(one-b2)*F(g*g)))
  w=F(one-F(lr*decay));p=F(F(p*w)-F(F(lr*F(m/c1))/F(F(np.sqrt(F(v/c2)))+eps)))
  for k,x in zip(('m','v','p'),(m,v,p)):out[k].append(x)
 return {k:np.array(x,dtype=F) for k,x in out.items()}
def default():
 return {k:F(v) for k,v in dict(b1=.9,b2=.95,one=1,lr=.001,decay=.01,c1=.1,c2=.05,eps=1e-8).items()}
rng=np.random.default_rng(20261224); cases=words=0
for n in (1,7,64,257):
 for seed in range(12):
  a={k:rng.normal(size=n).astype(F) for k in ('p','g','m','v')};a['v']=np.abs(a['v'])
  s=default();s['lr']=F((seed+1)*.0001);out=eval_graph(a,s);ref=reference(a,s)
  for k in out:assert np.array_equal(out[k].view(np.uint32),ref[k].view(np.uint32)),(n,seed,k);words+=n
  cases+=1
def fresh():
 return {k:np.ones(8,dtype=F) for k in ('p','g','m','v')},default()
bad=[]
def check(label,mut):
 a,s=fresh();mut(a,s);snap={k:v.tobytes() for k,v in a.items()}
 try:eval_graph(a,s)
 except (ValueError,FloatingPointError):pass
 else:raise AssertionError(label)
 assert all(v.tobytes()==snap[k] for k,v in a.items());bad.append(label)
check('exact alias',lambda a,s:a.update(m=a['p']))
def overlap(a,s):
 base=np.ones(9,dtype=F);a.update(p=base[:8],m=base[1:])
check('partial alias',overlap)
check('strided',lambda a,s:a.update(m=np.ones(16,dtype=F)[::2]))
check('dtype',lambda a,s:a.update(p=a['p'].astype(np.float64)))
check('length',lambda a,s:a.update(p=a['p'][:7]))
check('misaligned',lambda a,s:a.update(p=np.ndarray(8,dtype=F,buffer=bytearray(33),offset=1)))
check('nonfinite',lambda a,s:a['g'].__setitem__(0,np.inf))
check('zero c1',lambda a,s:s.update(c1=F(0)))
check('negative eps',lambda a,s:s.update(eps=F(-1)))
check('double scalar',lambda a,s:s.update(lr=np.float64(.1)))
check('overflow intermediate',lambda a,s:a['g'].__setitem__(0,np.finfo(F).max))
check('negative variance',lambda a,s:a['v'].__setitem__(0,F(-100)))
check('read-only output',lambda a,s:a['p'].setflags(write=False))
print(json.dumps(dict(numpy=np.__version__,cases=cases,exact_FP32_words=words,refused_controls=bad,no_mutation_on_refusal=True,scope='graph vs independent scalar NumPy pointwise evaluation, not native lowering or physical traffic')))
