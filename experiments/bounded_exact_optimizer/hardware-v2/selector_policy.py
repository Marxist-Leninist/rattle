"""Exact integer policy, no model inferred for unknown hardware or out-of-domain inputs."""
import random,json,pathlib
CAP=3_000_000_000_000
MEM=1<<40
def term(ops,ns):
 if type(ops)!=int or type(ns)!=int or not 0<=ops<=10**9 or not 0<=ns<=10**9:return None
 return (ops*ns+999_999)//1_000_000
def phases(a,b,c):
 if any(type(x)!=int or not 0<=x<=10**12 for x in (a,b,c)):return None
 return a+b+c
def select(a,b,budget,fp):
 # 'qualified' includes independent heldout quality gate and domain admission.
 for x in (a,b):
  if x.get('fingerprint')!=fp or not x.get('qualified'):return 'abstain'
  if any(type(x[k])!=int for k in ('lo','hi','bytes')):return 'abstain'
  if not 0<=x['lo']<=x['hi']<=CAP or not 0<=x['bytes']<=MEM:return 'abstain'
 if type(budget)!=int or not 0<=budget<=MEM or max(a['bytes'],b['bytes'])>budget:return 'abstain'
 return 'a' if a['hi']<b['lo'] else 'b' if b['hi']<a['lo'] else 'abstain'
def main():
 rng=random.Random(5328);n=0;abort=0
 for i in range(10000):
  f=lambda:dict(lo=rng.randint(0,1000),hi=0,bytes=rng.randint(0,1000),fingerprint='fixed',qualified=True)
  a=f();b=f()
  for x in (a,b):x['hi']=x['lo']+rng.randint(0,100)
  bud=rng.randint(0,1000);s=select(a,b,bud,'fixed')
  if s!='abstain':
   pick,other=(a,b) if s=='a' else (b,a)
   assert pick['hi']<other['lo'] and max(a['bytes'],b['bytes'])<=bud
  else:abort+=1
  if max(a['bytes'],b['bytes'])<=bud and (a['hi']<b['lo'] or b['hi']<a['lo']):assert s!='abstain'
  n+=1
  assert select(a,b,bud,'different')=='abstain'
  x=dict(a,qualified=False);assert select(x,b,bud,'fixed')=='abstain'
  assert select(a,b,-1,'fixed')=='abstain'
 for x in (0,1,10**9):
  for y in (0,1,10**9):z=term(x,y);assert z*10**6>=x*y and (z==0 or (z-1)*10**6<x*y)
 assert term(10**9+1,1) is None and phases(10**12,10**12,10**12)==CAP and phases(10**12+1,0,0) is None
 pathlib.Path('SELECTOR_RESULTS.json').write_text(json.dumps(dict(random_cases=n,abstentions=abort,wrong_identity_or_unqualified_or_invalid_budget_rejected=3*n,rounding_boundaries=9,source_contracts='staged Rattle; theorem not yet run'),indent=2))
if __name__=='__main__':main()
