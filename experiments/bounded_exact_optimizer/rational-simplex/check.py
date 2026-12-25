"""Independent exact primal/dual/Farkas and complete/partial tree checker.
No optimization loop, no tableau/pivot implementation.
"""
from fractions import Fraction as F
class Rejected(ValueError):pass
def need(x,msg):
 if not x:raise Rejected(msg)
def rows(m,box):
 n=len(m['c']);A=[r.copy() for r in m['A']];b=m['b'][:]
 A += [{i:F(1)} for i in range(n)]+[{i:F(-1)} for i in range(n)]
 b += [u for l,u in box]+[-l for l,u in box]
 return A,b
def primal(m,x,box,integer=True):
 n=len(m['c']);need(x is not None and len(x)==n and all(isinstance(z,F) for z in x),'primal dimension')
 for i,(lo,hi) in enumerate(box):need(lo<=x[i]<=hi and (not integer or not m['integer'][i] or x[i].denominator==1),'primal box/integrality')
 for r,b in zip(m['A'],m['b']):need(sum(a*x[j] for j,a in r.items())<=b,'primal row')
 return sum(a*b for a,b in zip(m['c'],x))
def dual(m,box,y,farkas=False):
 A,b=rows(m,box);n=len(m['c'])
 need(len(y)==len(A) and all(isinstance(z,F) and z>=0 for z in y),'dual shape/sign')
 z=[F(0)]*n
 for v,r in zip(y,A):
  for j,a in r.items():z[j]+=v*a
 target=[F(0)]*n if farkas else m['c'];need(z==target,'dual stationarity')
 obj=sum(a*b for a,b in zip(y,b));need(not farkas or obj<0,'Farkas not contradictory')
 return obj
def lp(m,r,box=None):
 box=m['bounds'] if box is None else box
 if r['status']=='optimal':
  need(primal(m,r['x'],box,False)==r['objective']==dual(m,box,r['certificate']['dual']),'strong duality')
 elif r['status']=='infeasible':dual(m,box,r['certificate']['farkas'],True)
 elif r['status']=='unknown':
  if r.get('x') is not None:primal(m,r['x'],box,False)
 else:raise Rejected('unknown LP status')
 return True
def milp(m,r):
 n=len(m['c']);L=r['lower']
 if L is None:need(r['x'] is None,'missing incumbent')
 else:need(primal(m,r['x'],m['bounds'])==L,'incumbent')
 front=[];count=0;expanded=0
 def walk(t,box):
  nonlocal count,expanded
  count+=1;need(count<=2*r['node_budget']+1,'certificate node cap')
  need(isinstance(t,list) and t,'tree')
  code=t[0]
  if code=='split':
   expanded+=1;need(len(t)==5 and type(t[1])==type(t[2])==int,'split')
   i,k=t[1:3];need(0<=i<n and m['integer'][i],'integer split');lo,hi=box[i];need(lo<=k<hi,'proper split')
   a=box[:];b=box[:];a[i]=(lo,F(k));b[i]=(F(k+1),hi);walk(t[3],a);walk(t[4],b)
  elif code=='dual':
   expanded+=1;need(len(t)==2 and L is not None and dual(m,box,t[1])<=L,'dual prune')
  elif code=='farkas':
   expanded+=1;need(len(t)==2,'Farkas record');dual(m,box,t[1],True)
  elif code in ('open','attempted_open'):
   expanded+=int(code=='attempted_open')
   need(len(t)==(3 if code=='attempted_open' else 2),'open record')
   u=sum(c*(hi if c>=0 else lo) for c,(lo,hi) in zip(m['c'],box));need(u==t[1],'frontier upper bound');front.append(u)
  else:raise Rejected('tree tag')
 walk(r['proof'],m['bounds'][:]);need(expanded==r['expanded']<=r['node_budget'],'expanded node budget')
 U=max([L]+front) if L is not None else max(front) if front else None
 unresolved=bool(front) and (L is None or U>L)
 status=('feasible_unproven' if L is not None else 'unknown') if unresolved else ('optimal_certified' if L is not None else 'infeasible_certified')
 gap=U-L if L is not None else None;rel=gap/max(F(1),abs(L)) if L is not None else None
 need(status==r['status'] and r['upper']==U and r['absolute_gap']==gap and r['relative_gap']==rel and r['frontier_count']==len(front),'status/gap')
 return True
