"""Independent bounded state/ownership model for futex_q lifetime, not actual kernel semantics."""
import itertools,json
# state: idle, pre-accounted, queued, unlinked, release-published, freed, abandoned
# action: account, enqueue, abort, unlink, publish, free; owner: free, waiter, waker
rules={(0,0,None):1,(1,1,1):2,(1,2,1):6,(2,3,2):3,(3,4,2):4,(4,5,None):5}
def step(s,a,o,mutant=None):
 if mutant=='publish_while_queued' and s==2 and a==4 and o==2:return 4
 if mutant=='enqueue_without_lock' and s==1 and a==1 and o==0:return 2
 return rules.get((s,a,o),rules.get((s,a,None),s))
def invariant(s,a,o,r):
 return (0<=r<=6 and (not (s<4 and r==4) or (s,a,o)==(3,4,2)) and (not(s<5 and r==5) or (s,a)==(4,5)) and (not(s==1 and r==2) or (a,o)==(1,1)) and (not(s==2 and r!=s) or (r,a,o)==(3,3,2)))
cases=list(itertools.product(range(7),range(6),range(3)))
assert all(invariant(s,a,o,step(s,a,o)) for s,a,o in cases)
mutants={}
for m in ['publish_while_queued','enqueue_without_lock']:
 bad=[(s,a,o,step(s,a,o,m)) for s,a,o in cases if not invariant(s,a,o,step(s,a,o,m))]
 assert bad;mutants[m]=bad
# Traverse all reachable lifecycle states from idle for all admitted/invalid actions.
reachable={0}
while True:
 n=reachable|{step(s,a,o) for s in reachable for a in range(6) for o in range(3)}
 if n==reachable:break
 reachable=n
assert reachable==set(range(7))
print(json.dumps({'scope':'finite lifecycle abstraction with externally correct exclusive owner, no actual list/lock/memory semantics','transitions':len(cases),'reachable_states':sorted(reachable),'false_transition_mutants':mutants},sort_keys=True))
