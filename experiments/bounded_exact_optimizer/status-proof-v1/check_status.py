"""Independently verify full/partial search coverage, bound and exact signed gaps."""
from fractions import Fraction as F
from verify import need,pr
def check(m,r):
 n=len(m['c']);L=r['lower'];x=r['x']
 need((x is None)==(L is None),"incumbent status")
 if x is not None:need(pr(m,x)==L,"incumbent objective")
 need(type(r['budget'])==type(r['expanded'])==int and 0<=r['expanded']<=r['budget']<=500000,"budget counter")
 opens=[];visited=0;expanded=0
 def upper(box):
  v=sum(m['c'][i]*(box[i][1] if m['c'][i]>=0 else box[i][0]) for i in range(n))
  for i,j,w in m['q']:v+=max(w*x*y for x in set(box[i]) for y in set(box[j]))
  return v
 def walk(t,box):
  nonlocal visited,expanded
  visited+=1;need(visited<=1000001,"proof size")
  need(isinstance(t,list) and t,"proof record")
  code=t[0]
  if code=='split':
   expanded+=1
   need(len(t)==5 and type(t[1])==type(t[2])==int and 0<=t[1]<n,"split")
   i,k=t[1:3];l,u=box[i];need(l<=k<u,"partition boundary")
   a=box[:];a[i]=(l,k);b=box[:];b[i]=(k+1,u);walk(t[3],a);walk(t[4],b)
  elif code=='infeasible':
   need(len(t)==2 and type(t[1])==int and 0<=t[1]<len(m['A']),"row")
   a=m['A'][t[1]];z=sum(a[i]*(box[i][0] if a[i]>=0 else box[i][1]) for i in range(n));need(z>m['b'][t[1]],"false infeasible")
  elif code=='bound':
   need(len(t)==2 and L is not None and upper(box)==t[1] and t[1]<=L,"invalid closed bound")
  elif code=='open':
   need(len(t)==2 and upper(box)==t[1],"invalid frontier upper")
   need(L is None or t[1]>L,"dominated frontier not normalized")
   opens.append(t[1])
  elif code=='leaf':
   expanded+=1
   need(len(t)==2 and L is not None and all(l==u for l,u in box),"incomplete leaf")
   need(pr(m,[l for l,u in box])==t[1] and t[1]<=L,"leaf")
  else:need(False,"unknown proof record")
 walk(r['proof'],m['bounds'][:]);need(expanded==r['expanded'],"wrong expanded-node count")
 # Recompute a status independently from verified coverage, not producer status.
 status=('feasible_unproven' if L is not None else 'unknown') if opens else ('optimal_certified' if L is not None else 'infeasible_certified')
 U=max([L]+opens) if L is not None else max(opens) if opens else None
 gap=U-L if L is not None else None
 relative=str(F(gap,max(1,abs(L)))) if gap is not None else None
 need(r['status']==status and r['upper']==U and r['absolute_gap']==gap and r['relative_gap']==relative and r['frontier_count']==len(opens),"status/bound/gap mismatch")
 return True
