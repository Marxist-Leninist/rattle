import sys,os,pathlib,json,random,struct,subprocess,time,statistics,math,hashlib
sys.path.insert(0,'..')
import optimizer as O
old=os.getcwd();os.chdir('..')
try:import native_oracle as N
finally:os.chdir(old)
from scipy.optimize import milp,Bounds,LinearConstraint
import numpy as np
P=pathlib.Path('.')
class Solver:
 def __init__(self,exe='./cut-proof'):
  self.p=subprocess.Popen([exe],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
 def call(self,b):
  self.p.stdin.write(struct.pack('<I',len(b))+b);self.p.stdin.flush()
  h=self.p.stdout.read(4);assert len(h)==4
  n=struct.unpack('<I',h)[0];assert 1<=n<=62525
  ans=self.p.stdout.read(n);assert len(ans)==n
  return ans
 def close(self):
  self.p.stdin.close();assert self.p.wait(timeout=20)==0
class Verifier:
 def __init__(self):
  self.p=subprocess.Popen(['./verifier'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL)
 def check(self,b,proof):
  self.p.stdin.write(struct.pack('<I',len(b))+b+struct.pack('<I',len(proof))+proof);self.p.stdin.flush()
  ans=self.p.stdout.read(1);assert ans in (b'\0',b'\1');return ans==b'\0'
 def close(self):
  self.p.stdin.close();assert self.p.wait(timeout=10)==0
def details(p,n):
 assert p[0]==0 and len(p)>=25
 obj,mask,nodes=struct.unpack_from('<QQQ',p,1)
 tags=[(p[25+i//4]>>(2*(i%4)))&3 for i in range(nodes)]
 return dict(objective=obj,mask=mask,nodes=nodes,proof_bytes=len(p),selected=[i+1 for i in range(n) if mask>>i&1],tags={str(i):tags.count(i) for i in range(4)})
def test_exact_bound():
 # Independent Python derivation of the same combinatorial inequality, tested
 # against exhaustive descendant maxima of actual random partial assignments.
 R=random.Random(88015);count=0;strict=0
 for _ in range(600):
  n=R.randint(3,9);E=[(i,j,R.randint(0,20)) for i in range(n) for j in range(i+1,n) if R.random()<.65]
  a=[R.choice([-1,-1,0,1]) for _ in range(n)];u=[i for i in range(n) if a[i]<0];k=R.randint(0,len(u))
  if not u:continue
  fixed=sum(w for i,j,w in E if a[i]>=0 and a[j]>=0 and a[i]!=a[j])
  pending=sum(w for i,j,w in E if a[i]<0 and a[j]<0)
  base=0;deg=[];delta=[]
  for i in u:
   n0=n1=du=0
   for x,y,w in E:
    if i not in (x,y):continue
    j=y if x==i else x
    if a[j]==0:n0+=w
    elif a[j]==1:n1+=w
    else:du+=w
   base+=n1;delta.append(n0-n1);deg.append(du)
  top=lambda x:sum(sorted(x,reverse=True)[:k])
  bounds=[fixed+base+top(delta)+pending,fixed+base+top([d+p for d,p in zip(delta,deg)]),fixed+base+sum(deg)+top([d-p for d,p in zip(delta,deg)])]
  z=-1
  from itertools import combinations
  for inds in combinations(u,k):
   b=a[:];chosen=set(inds)
   for i in u:b[i]=int(i in chosen)
   z=max(z,sum(w for i,j,w in E if b[i]!=b[j]))
  assert all(x>=z for x in bounds)
  strict+=int(min(bounds)<bounds[0]);count+=1
 return dict(partial_boxes=count,strictly_tighter_than_pending_sum=strict)
def highs_problem(m):
 n=len(m['c']);c=list(m['c']);A=[list(r) for r in m['A']];b=list(m['b']);bounds=list(m['bounds'])
 for i,j,q in m['q']:
  k=len(c);c.append(q);bounds.append([0,1])
  for row in A:row.append(0)
  a=[0]*len(c);a[k]=1;a[i]=-1;A.append(a);b.append(0)
  a=[0]*len(c);a[k]=1;a[j]=-1;A.append(a);b.append(0)
  a=[0]*len(c);a[k]=-1;a[i]=1;a[j]=1;A.append(a);b.append(1)
 return -np.asarray(c,dtype=float),Bounds(*np.array(bounds).T),LinearConstraint(np.asarray(A),-np.inf,np.asarray(b)),np.ones(len(c))
def main():
 source=json.loads(pathlib.Path('../RESULTS.json').read_text());E=[tuple(e) for e in source['rows'][1]['edges']];n=20;k=10
 m=O.balanced_cut(n,E,k,True);req=N.cut_req(n,E,k,True)
 s=Solver();v=Verifier();p=s.call(req);assert p[0]==0 and v.check(req,p)
 f=details(p,n);assert f['objective']==627
 P.joinpath('public-proof.bin').write_bytes(p)
 # Native proof generation + exact independent verifier vs solver-only HiGHS, paired same warm core.
 times={z:[] for z in ('proof_solve','verify','total','highs_solve')}
 c,bounds,cons,integ=highs_problem(m)
 for q in range(9):
  for arm in (('proof','highs') if q%2==0 else ('highs','proof')):
   if arm=='proof':
    t=time.monotonic();pp=s.call(req);mid=time.monotonic()
    assert pp==p and v.check(req,pp);end=time.monotonic()
    times['proof_solve'].append(mid-t);times['verify'].append(end-mid);times['total'].append(end-t)
   else:
    t=time.monotonic();r=milp(c,integrality=integ,bounds=bounds,constraints=cons,options={'time_limit':5,'mip_rel_gap':0});d=time.monotonic()-t
    assert r.status==0;xx=[int(round(x)) for x in r.x[:n]];assert O.feasible(m,xx) and O.obj(m,xx)==627
    times['highs_solve'].append(d)
 R=random.Random(79193);ok=0;fallback=0;mut=0;stats=[]
 for q in range(128):
  nn=R.randint(2,13);fix=bool(q%2);kk=R.randint(0,nn-int(fix))
  ee=[(i,j,R.randint(0,25)) for i in range(nn) for j in range(i+1,nn) if R.random()<.5]
  rr=N.cut_req(nn,ee,kk,fix);ans=s.call(rr);exact=O.cut_exact(nn,ee,kk,fix)
  if ans==b'\2':fallback+=1;continue
  assert ans[0]==0 and v.check(rr,ans);info=details(ans,nn);assert info['objective']==exact['objective']
  stats.append((info['nodes'],info['proof_bytes']));ok+=1
  # Incorrect incumbent objective.
  z=bytearray(ans);struct.pack_into('<Q',z,1,info['objective']+1);assert not v.check(rr,z);mut+=1
  # Omitted trailing coverage.
  z=bytearray(ans[:-1]);assert not v.check(rr,z);mut+=1
  # Root forced to impossible-cardinality leaf: impossible because root valid.
  z=bytearray(ans);z[25]&=252;assert not v.check(rr,z);mut+=1
 # Mutants on frozen large proof, including duplicate/unreachable payload.
 bad=[p+b'\0',p[:-1],bytes([1])+p[1:]]
 z=bytearray(p);struct.pack_into('<Q',z,9,1<<n);bad.append(z)
 z=bytearray(p);struct.pack_into('<Q',z,17,f['nodes']+1);bad.append(z)
 z=bytearray(p);z[25]=(z[25]&252)|2;bad.append(z)
 for x in bad:assert not v.check(req,x);mut+=1
 s.close();v.close()
 out=dict(frozen=f,proof_sha256=hashlib.sha256(p).hexdigest(),samples=times,medians={k0:statistics.median(t) for k0,t in times.items()},random_exact=ok,cap_fallback=fallback,mutants_rejected=mut,random_max_proof_bytes=max(z[1] for z in stats),bound_controls=test_exact_bound(),scope='native Rattle proof producer --unproved; independently checked explicit disjunction coverage, combinatorial upper bounds, feasibility and incumbent objective; no whole-engine theorem')
 P.joinpath('PROOF_RESULTS.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
if __name__=='__main__':main()
