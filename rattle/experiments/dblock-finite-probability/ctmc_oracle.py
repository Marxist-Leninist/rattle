"""Exact-rational uniformization enclosure for a tiny finite homogeneous
absorbing-mask CTMC. Includes unfinished states in normalized mass; conditional
complete-string likelihood explicitly divides by completion mass.
Not a claim that a neural continuous diffusion has this finite generator.
"""
from fractions import Fraction as F
from itertools import product
from math import factorial
from metric_oracle_v3 import need,pmf,forward_dp,nll_interval_from_mass
def exp_pos_bounds(x,K=48):
 x=F(x);need(0<=x<=16 and K>=32 and x<K+2,'exp enclosure bounds')
 t=F(1);s=t
 for k in range(1,K+1):t=t*x/k;s+=t
 first=t*x/(K+1);tail=first/(1-x/F(K+2))
 return s,s+tail
def transition(state,V,rates,conditional,L):
 rows={};exit=F(0)
 for i,v in enumerate(state):
  if v>=0:continue
  rate=F(rates[i]);need(rate>=0,'rate')
  p=pmf(conditional(state,i));need(len(p)==V,'symbol pmf')
  for a,w in enumerate(p):
   z=list(state);z[i]=a;z=tuple(z)
   rows[z]=rows.get(z,F(0))+rate*w/L
  exit+=rate
 need(exit<=L,'uniformization intensity')
 rows[state]=rows.get(state,F(0))+1-exit/L
 need(sum(rows.values())==1 and all(x>=0 for x in rows.values()),'stochastic row')
 return rows
def distribution(T,V,rates,t,conditional,K=40):
 need(1<=T<=3 and 2<=V<=3 and len(rates)==T and type(K) is int and 20<=K<=64,'CTMC scope')
 rs=[F(x) for x in rates];need(all(x>0 for x in rs),'positive reveal rates')
 L=sum(rs);x=L*F(t);need(0<=x<=16,'horizon')
 states=list(product(range(-1,V),repeat=T));P={s:transition(s,V,rs,conditional,L) for s in states}
 e_lo,e_hi=exp_pos_bounds(x)
 poiss_lo,poiss_hi=1/e_hi,1/e_lo
 vec={(-1,)*T:F(1)};coeff=F(1);summed={s:F(0) for s in states};coeffsum=F(0)
 for k in range(K+1):
  coeffsum+=coeff
  for s,w in vec.items():summed[s]+=coeff*w
  nxt={}
  for s,w in vec.items():
   for ns,p in P[s].items():nxt[ns]=nxt.get(ns,F(0))+w*p
  need(sum(nxt.values())==1,'normalized embedded chain')
  vec=nxt;coeff*=x/F(k+1)
 lower={s:poiss_lo*summed[s] for s in states}
 # Remainder bound from total omitted Poisson mass, including exp enclosure.
 tail_hi=1-poiss_lo*coeffsum
 need(tail_hi>=0,'tail')
 upper={s:min(F(1),poiss_hi*summed[s]+tail_hi) for s in states}
 need(sum(lower.values())<=1<=sum(upper.values()),'normalized distribution enclosure')
 def event(predicate):
  mass=sum(summed[s] for s in states if predicate(s))
  return poiss_lo*mass,min(F(1),poiss_hi*mass+tail_hi)
 return dict(lower=lower,upper=upper,tail_hi=tail_hi,event=event,rows=len(P),K=K)
def conditional_complete(d,x):
 p=d['event'](lambda s:s==x);complete=d['event'](lambda s:all(v>=0 for v in s))
 need(complete[0]>0,'completion mass positive')
 lo=p[0]/complete[1];hi=min(F(1),p[1]/complete[0])
 return dict(sequence_given_complete=(lo,hi),nll=nll_interval_from_mass(lo,hi),completion=complete)
