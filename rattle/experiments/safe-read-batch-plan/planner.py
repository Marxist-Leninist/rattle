"""Read-only plan, not authorization or a dispatcher. Caller must supply trusted scopes,
authorization receipts and immutable snapshot IDs; executor rechecks all at dispatch.
No automatic coalescing of arbitrary shell commands, writes, volatile reads, secrets or
cross-scope results. A plan may group same-server independent already-authorized calls."""
from dataclasses import dataclass
from collections import defaultdict
import json
ALLOWED=frozenset(('arch','word_bits','page_size','cpu_count','pinned_blob_digest','pinned_schema_version'))
@dataclass(frozen=True)
class Task:
 id:int; scope:str; server:str; snapshot:str; op:str; args:tuple; deps:tuple; authorized:bool; expires:int; cost:int; stable:bool=True
def key(t):
 return t.scope,t.server,t.snapshot,t.op,t.args
def validate(t,now):
 return (isinstance(t,Task) and t.authorized is True and t.stable is True and
         isinstance(t.expires,int) and t.expires>now and bool(t.scope) and bool(t.snapshot) and bool(t.server) and
         t.op in ALLOWED and type(t.cost) is int and 0<t.cost<=4096 and isinstance(t.args,tuple) and all(type(x) in (str,int) for x in t.args))
def plan(tasks,done,now,blocked=frozenset(),max_tasks=8,max_cost=4096):
 if type(max_tasks)!=int or not 1<=max_tasks<=32 or type(max_cost)!=int or not 1<=max_cost<=65536 or type(now)!=int or now<0:raise ValueError('bad budget/time')
 if type(tasks) not in (list,tuple) or len(tasks)>256:raise ValueError('bad task array')
 if type(done) not in (set,frozenset) or any(type(i)!=int for i in done):raise ValueError('bad done')
 if type(blocked) not in (set,frozenset) or any(type(i)!=str for i in blocked):raise ValueError('bad blocked servers')
 for t in tasks:
  if not isinstance(t,Task) or type(t.id)!=int or t.id<0 or type(t.deps)!=tuple or any(type(x)!=int or x<0 for x in t.deps) or len(set(t.deps))!=len(t.deps):raise ValueError('bad task identity/dependency')
  if any(type(v)!=str or len(v)>256 for v in (t.scope,t.server,t.snapshot,t.op)) or type(t.args)!=tuple or len(t.args)>32 or any(type(x) not in (str,int) or (type(x)==str and len(x)>1024) for x in t.args):raise ValueError('bad task fields')
 if len({t.id for t in tasks})!=len(tasks):raise ValueError('duplicate ID')
 byid={t.id:t for t in tasks}
 if not set(done)<=set(byid):raise ValueError('unknown done')
 if any(not set(t.deps)<=set(byid) or t.id in t.deps for t in tasks):raise ValueError('bad dependency')
 # Acyclic topological admission separately; caller cannot make a cycle ready by force.
 active=set();finished=set()
 def visit(i):
  if i in active:raise ValueError('cycle')
  if i in finished:return
  active.add(i)
  for dep in byid[i].deps:visit(dep)
  active.remove(i);finished.add(i)
 for i in byid:visit(i)
 ready=[t for t in sorted(tasks,key=lambda t:t.id) if t.id not in done and all(d in done for d in t.deps) and validate(t,now) and t.server not in blocked]
 groups=[];used=set();deferred=[]
 for t in ready:
  if t.id in used:continue
  if t.cost>max_cost:deferred.append(t.id);continue
  same=[x for x in ready if x.id not in used and (x.scope,x.server,x.snapshot)==(t.scope,t.server,t.snapshot)]
  group=[]; representatives={};spent=0
  for x in same:
   k=key(x)
   if len(group)>=max_tasks:break
   # Recheck cost for actual transmitted representatives, not aliases; alias counts toward max_tasks.
   if k not in representatives and spent+x.cost>max_cost:continue
   if k not in representatives:representatives[k]=x.id;spent+=x.cost
   group.append((x.id,representatives[k]));used.add(x.id)
  if group:groups.append(dict(scope=t.scope,server=t.server,snapshot=t.snapshot,cost=spent,rows=group))
 return dict(groups=groups,deferred=deferred)
