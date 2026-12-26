from planner import *
import random,itertools,json
R=random.Random(251226);cases=0;calls=0;groups=0;aliases=0;rejected=0;validated=0
for case in range(1200):
 n=R.randint(1,32);now=50
 tasks=[]
 for i in range(n):
  deps=tuple(sorted(R.sample(range(i),min(i,R.randint(0,3)))))
  tasks.append(Task(i,R.choice(('a','b')),R.choice(('g','p')),R.choice(('v1','v2')),R.choice(tuple(sorted(ALLOWED))),tuple([R.randrange(2)]),deps,R.random()>.12,R.choice((49,51,100)),R.randint(1,150),R.random()>.12))
 done=set()
 # Only mark a task done if legitimate, ready and an earlier mock execution returned.
 for _ in range(R.randint(0,5)):
  for t in tasks:
   if t.id not in done and all(d in done for d in t.deps) and t.authorized and t.expires>now and t.stable and R.random()<.35:done.add(t.id)
 blocked=frozenset({'p'}) if case%5==0 else frozenset()
 mx=R.randint(1,8);budget=R.randint(60,400)
 result=plan(tasks,done,now,blocked,mx,budget)
 independent={t.id for t in tasks if t.id not in done and set(t.deps)<=done and t.authorized and t.stable and t.expires>now and t.op in ALLOWED and t.server not in blocked and t.cost<=budget}
 got=set();by={t.id:t for t in tasks}
 for g in result['groups']:
  assert len(g['rows'])<=mx and g['cost']<=budget
  reps={}
  for i,j in g['rows']:
   assert i in independent and i not in got
   x,y=by[i],by[j];assert (x.scope,x.server,x.snapshot)==(g['scope'],g['server'],g['snapshot'])
   assert (x.scope,x.server,x.snapshot,x.op,x.args)==(y.scope,y.server,y.snapshot,y.op,y.args)
   assert j<=i and j in independent
   if i==j:reps[j]=x.cost
   else:assert j in reps;aliases+=1
   got.add(i);validated+=1
  assert sum(reps.values())==g['cost']
 assert got==independent,(got,independent,result)
 calls+=len(independent);groups+=len(result['groups']);cases+=1
# Critical malformed and scope/snapshot cases.
def task(i,scope='a',server='g',snapshot='v1',op='arch',deps=(),auth=True,expires=100,stable=True,cost=1):
 return Task(i,scope,server,snapshot,op,(),deps,auth,expires,cost,stable)
for x in [[task(1),task(1)], [task(1,deps=(2,)),task(2,deps=(1,))], [task(1,deps=(2,))], [task(1,deps=(1,))]]:
 try:plan(x,set(),50)
 except ValueError: rejected+=1
 else:raise AssertionError(x)
t=[task(1),task(2),task(3,scope='b'),task(4,snapshot='v2'),task(5,server='p'),task(6,auth=False),task(7,expires=50),task(8,op='shell'),task(9,deps=(1,)),task(10,stable=False)]
r=plan(t,set(),50);assert [z for g in r['groups'] for z in g['rows']]==[(1,1),(2,1),(3,3),(4,4),(5,5)]
# Distinct scope and snapshot cannot use representative ID1.
assert len(r['groups'])==4
assert not plan([task(1)],set(),50,{'g'})['groups']
bad_fields=[
 [Task(1,[], 'g','v','arch',(),(),True,100,1)],
 [Task(1,'a','g','v','arch',([1],),(),True,100,1)],
 [Task(1,'a','g','v','arch',(),(1,1),True,100,1)],
 [Task(1,'a','g','v','arch',(),([1],),True,100,1)],
 [Task(True,'a','g','v','arch',(),(),True,100,1)],
 [task(i) for i in range(257)]
]
for x in bad_fields:
 try:plan(x,set(),50)
 except ValueError:rejected+=1
 else:raise AssertionError('malformed field accepted')
print(json.dumps(dict(workflows=cases,validated_ready_tasks=validated,serial_calls=calls,planned_batches=groups,same_scope_snapshot_aliases=aliases,malformed_rejects=rejected,explicit_scope_dependency_expiry_controls=10,scope='synthetic model, not actual SG dispatcher',illustrative_call_reduction=1-groups/calls),indent=2))
