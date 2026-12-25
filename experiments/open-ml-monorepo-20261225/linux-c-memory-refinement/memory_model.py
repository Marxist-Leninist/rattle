"""Exhaustive finite independent TSO/SC educational model.
Not herd7/LKMM or full x86 memory/lock model; official LKMM definitions are pinned separately.
"""
from collections import deque
import json
def search(initial,steps,finish,bad):
 q=deque([initial]);parent={initial:None};term=set();out=set();witness=None
 while q:
  s=q.popleft()
  if bad(s) and witness is None:
   trace=[];cur=s
   while parent[cur] is not None:
    prev,op=parent[cur];trace.append(op);cur=prev
   witness=list(reversed(trace))
  if finish(s):term.add(s)
  for ns,label in steps(s):
   if ns not in parent:parent[ns]=(s,label);q.append(ns)
 return {'states':len(parent),'terminal_states':len(term),'bad_witness':witness},term
# TSO: FIFO per-thread buffers, global coherent memory, own-store forwarding,
# full fences and locked atomic RMW only after own buffer drains.
def tso_case(programs,observe,badout,*,lifo=False):
 initial=((0,0),(0,0),((),()),((-1,-1),(-1,-1)))
 def steps(s):
  pc,mem,buffs,regs=s
  for i in range(2):
   if buffs[i]:
    j=-1 if lifo else 0;address,value=buffs[i][j];nm=list(mem);nm[address]=value;nb=list(buffs);nb[i]=buffs[i][:-1] if lifo else buffs[i][1:]
    yield (pc,tuple(nm),tuple(nb),regs),f'T{i}:flush([{address}]={value})'
   if pc[i]<len(programs[i]):
    op,*arg=programs[i][pc[i]];np=list(pc);np[i]+=1;nm=list(mem);nb=list(buffs);nr=list(regs)
    if op=='S':nb[i]=buffs[i]+(tuple(arg),)
    elif op=='L':
     address,reg=arg;own=[v for a,v in buffs[i] if a==address];r=list(regs[i]);r[reg]=own[-1] if own else mem[address];nr[i]=tuple(r)
    elif op=='F':
     if buffs[i]:continue
    elif op=='A':
     if buffs[i]:continue
     address=arg[0];nm[address]+=1
    else:raise AssertionError(op)
    yield (tuple(np),tuple(nm),tuple(nb),tuple(nr)),f'T{i}:{op}{arg}'
 def finish(s):return all(s[0][i]==len(programs[i]) and not s[2][i] for i in range(2))
 def bad(s):return finish(s) and observe(s[3])==badout
 row,term=search(initial,steps,finish,bad)
 row['outcomes']=sorted(set(observe(s[3]) for s in term));row['bad_outcome']=badout;row['bad_reachable']=row['bad_witness'] is not None
 return row
def sb(f0,f1,locked=False):
 left=[('A',0)] if locked else [('S',0,1)]
 return [left+([('F',)] if f0 else [])+[('L',1,0)],[('S',1,1)]+([('F',)] if f1 else [])+[('L',0,0)]]
def obs_sb(r):return (r[0][0],r[1][0])
def obs_mp(r):return tuple(r[1])
rows={}
for name,f0,f1,locked in [('sb_relaxed',0,0,0),('sb_two_mb',1,1,0),('sb_mutant_remove_a',0,1,0),('sb_mutant_remove_b',1,0,0),('futex_x86_locked_inc_and_mb',0,1,1),('futex_x86_remove_waker_mb',0,0,1)]:
 rows[name]=tso_case(sb(f0,f1,locked),obs_sb,(0,0))
mp=[[('S',0,1),('S',1,1)],[('L',1,0),('L',0,1)]]
rows['mp_tso_release_acquire']=tso_case(mp,obs_mp,(1,0))
rows['mp_mutant_nonfifo_flush']=tso_case(mp,obs_mp,(1,0),lifo=True)
for n in ['sb_two_mb','futex_x86_locked_inc_and_mb','mp_tso_release_acquire']:assert not rows[n]['bad_reachable']
for n in ['sb_relaxed','sb_mutant_remove_a','sb_mutant_remove_b','futex_x86_remove_waker_mb','mp_mutant_nonfifo_flush']:assert rows[n]['bad_reachable']
# Atomic lock ownership versus a deliberately non-atomic check-then-set.
def ownership(mutant):
 def steps(s):
  lock,pcs=s
  for i,p in enumerate(pcs):
   a=list(pcs)
   if p==0 and lock==0:
    a[i]=3 if mutant else 1;yield (0 if mutant else i+1,tuple(a)),f'T{i}:observe/acquire'
   elif p==3:
    a[i]=1;yield (i+1,tuple(a)),f'T{i}:unchecked-store-enter'
   elif p==1:
    a[i]=2;yield (0,tuple(a)),f'T{i}:release'
 def bad(s):return s[1]==(1,1)
 return search((0,(0,0)),steps,lambda s:s[1]==(2,2),bad)[0]
locks={'atomic_owner':ownership(False),'split_check_set_mutant':ownership(True)}
assert locks['atomic_owner']['bad_witness'] is None and locks['split_check_set_mutant']['bad_witness']
# Source-shaped SC abstraction: one waiter, one waker, one bucket,
# explicit lock and count, no timeout/requeue/PI, user word changes exactly once.
# State: waiter pc, waker pc, word, count, lock (0/free,1/waiter,2/waker),
# list node queued, lock_ptr-null publication, released/free eligibility.
def queue_model(mutant):
 initial=(0,0,0,0,0,False,False,False)
 def steps(s):
  w,a,y,n,l,q,p,f=s
  if w==0:yield (1,a,y,n+1,l,q,p,f),'waiter:account before lock'
  elif w==1 and l==0:yield (2,a,y,n,1,q,p,f),'waiter:lock'
  elif w==2:
   assert l==1
   if y:yield (6,a,y,n-1,0,q,p,True),'waiter:recheck changed, decrement/unlock'
   else:yield (3,a,y,n,l,q,p,f),'waiter:recheck expected'
  elif w==3:
   assert l==1;yield (4,a,y,n,l,True,p,f),'waiter:enqueue under lock'
  elif w==4:
   assert l==1;yield (5,a,y,n,0,q,p,f),'waiter:unlock and ready-sleep'
  elif w==5 and p:yield (6,a,y,n,l,q,p,True),'waiter:observe published null, free'
  if a==0:yield (w,1,1,n,l,q,p,f),'waker:word changed'
  elif a==1:
   pending=q if mutant=='skip_unaccounted' else n>0
   yield (w,2 if pending else 6,y,n,l,q,p,f),'waker:pending check'
  elif a==2 and l==0:yield (w,3,y,n,2,q,p,f),'waker:lock'
  elif a==3:
   assert l==2
   if q:
    if mutant=='early_ptr':yield (w,4,y,n,l,q,True,f),'waker:WRONG publish before unqueue'
    else:yield (w,4,y,n-1,l,False,p,f),'waker:unqueue/decrement'
   else:yield (w,5,y,n,l,q,p,f),'waker:no node'
  elif a==4:
   assert l==2
   if mutant=='early_ptr':yield (w,5,y,n-1,l,False,p,f),'waker:late unqueue'
   else:yield (w,5,y,n,l,q,True,f),'waker:release publish null'
  elif a==5:
   assert l==2;yield (w,6,y,n,0,q,p,f),'waker:unlock, wake saved task'
 def bad(s):
  w,a,y,n,l,q,p,f=s
  return (f and q) or (n<0 or n>1) or (q and n!=1) or (w==5 and a==6 and y==1 and q and not p and l==0)
 return search(initial,steps,lambda s:s[0]==6 and s[1]==6,bad)[0]
queues={k:queue_model(k) for k in ['correct','skip_unaccounted','early_ptr']}
assert queues['correct']['bad_witness'] is None and queues['skip_unaccounted']['bad_witness'] and queues['early_ptr']['bad_witness']
print(json.dumps({'scope':'exhaustive finite independent TSO and source-shaped SC queue models, not LKMM/herd7, exact Linux lock or memory implementation proof','tso':rows,'lock':locks,'queue':queues},sort_keys=True))
