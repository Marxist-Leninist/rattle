"""Independent completed-op oracle and a finite RCU lifetime model.

No claim of direct kernel API execution, weak-memory coverage or LKMM proof.
"""
import collections
import itertools
import json
import random

U = 2**32
S = 3*2**30
M = 2**31-1

def s32(raw):
    return raw if raw <= M else raw-U

def source(raw, limit):
    # Branch by signed old value and wrapped atomic result as in pinned C.
    old = s32(raw)
    added = s32((raw+1)%U)
    sub = (raw-1)%U
    bad = old < 0 or added < 0
    incnz = 0 if old == 0 else S if bad else (raw+1)%U
    inc = S if old == 0 or bad else (raw+1)%U
    dec = 0 if old == 1 else S if old <= 0 else sub
    limited = raw+1 if old != 0 and old < limit else raw
    return incnz, inc, dec, int(old==1), 0 if old==1 else raw, limited

def model(raw, limit):
    positive = 1 <= raw <= M
    incnz = 0 if raw == 0 else raw+1 if 0 < raw < M else S
    inc = raw+1 if 0 < raw < M else S
    dec = raw-1 if positive else S
    return incnz, inc, dec, int(raw==1), 0 if raw==1 else raw, raw+1 if 0 < raw < limit else raw

def refcount_controls():
    rng = random.Random(0x6e0e)
    edges = (0,1,2,3,M-2,M-1,M,M+1,M+2,S-1,S,S+1,U-2,U-1)
    cases = list(itertools.product(edges,(0,1,2,3,M-1,M)))
    cases += [(rng.randrange(U),rng.randrange(M+1)) for _ in range(100_000)]
    mutants = [0,0,0,0,0,0]
    for raw,limit in cases:
        expected = source(raw,limit)
        candidate = model(raw,limit)
        assert expected[:5]==candidate[:5], (raw,expected,candidate)
        if raw<=M:
            assert expected[5]==candidate[5]
        wrong = ((raw+1)%U, 1 if raw==0 else candidate[1],
                 (raw-1)%U, int(raw<=1), 0 if raw<=2 else raw,
                 raw+1 if 0<raw<=limit else raw)
        for i,(x,y) in enumerate(zip(candidate,wrong)):
            if i!=5 or raw<=M:
                mutants[i]+=int(x!=y)
    assert all(mutants)
    return {'cases':len(cases),'limited_cases':sum(raw<=M for raw,_ in cases),
            'wrong_operation_mismatches':mutants}

# Reader states: 0 not yet started, 1 active old, 2 active new, 3 done.
# Updater phase: 0 old published, 1 removed and pending reader snapshot,
# 2 grace completed and old reclaimed. At most one critical section per reader.
def explore(mutant=None):
    start=((0,0),0,0)
    seen={start:()}; q=collections.deque([start]); edges=0
    while q:
        state=q.popleft(); readers,phase,pending=state
        path=seen[state]
        if phase==2 and 1 in readers:
            return {'states':len(seen),'edges':edges,'counterexample':path}
        successors=[]
        for i,r in enumerate(readers):
            v=list(readers)
            if r==0:
                v[i]=1 if phase==0 else 2
                successors.append((f'reader{i}:begin',(tuple(v),phase,pending)))
            elif r in (1,2):
                v[i]=3
                successors.append((f'reader{i}:end',(tuple(v),phase,pending & ~(1<<i))))
        if phase==0:
            snapshot=sum(1<<i for i,r in enumerate(readers) if r==1)
            if mutant=='wrong_snapshot': snapshot=0
            successors.append(('remove+snapshot',(readers,1,snapshot)))
        if phase==1 and (pending==0 or mutant=='premature'):
            successors.append(('reclaim',(readers,2,pending)))
        for label,nxt in successors:
            edges+=1
            if nxt not in seen: seen[nxt]=path+(label,);q.append(nxt)
    return {'states':len(seen),'edges':edges,'counterexample':None}

if __name__=='__main__':
    good=explore(); wrong={x:explore(x) for x in ('premature','wrong_snapshot')}
    assert not good['counterexample'] and all(x['counterexample'] for x in wrong.values())
    print(json.dumps({'refcount':refcount_controls(),'RCU_model':good,
      'RCU_mutants':wrong,'scope':'completed sequential raw arithmetic; bounded two-reader snapshot model'},indent=2))
