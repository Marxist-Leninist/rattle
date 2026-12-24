#!/usr/bin/env python3
"""Actual Rattle ABI boundary tests against independent integer oracle."""
import json,random,sys
import quality_host as Q
p=Q.Native(sys.argv[1],sys.argv[2]);r=Q.Reference();g=random.Random(73101)
maxu=Q.MAXU;counts={}
def test(name,rows):
 for args in rows:
  assert getattr(p,name)(*args)==getattr(r,name)(*args),(name,args)
  counts[name]=counts.get(name,0)+1
edge=[0,1,999,1000,99999,100000,100001,19999999,20000000,20000001,maxu-1,maxu]
test('quality_three',([g.choice(edge+[g.randrange(20000001)]) for _ in range(6)]+[g.choice(edge)] for i in range(4096)))
test('wins_three',([g.choice(edge+[g.randrange(maxu+1)]) for _ in range(9)] for i in range(4096)))
test('admit_candidate',([g.randrange(2),g.randrange(2),g.randrange(2),g.choice([2,3,4,maxu]),*[g.randrange(2) for _ in range(5)],*[g.choice(edge+[g.randrange(maxu+1)]) for _ in range(5)]] for i in range(4096)))
test('admit_baseline',([g.randrange(2),g.randrange(2),g.randrange(2),g.choice([2,3,4,maxu]),*[g.choice(edge+[g.randrange(maxu+1)]) for _ in range(5)]] for i in range(4096)))
test('diagnose',([g.randrange(2),*[g.choice(edge+[g.randrange(maxu+1)]) for _ in range(5)]] for i in range(4096)))
test('roofline_floor_ns',([g.choice(edge+[g.randrange(2**32)]),g.choice(edge+[g.randrange(maxu+1)])] for i in range(4096)))
test('objective_score',([g.randrange(6),*[g.choice(edge) for _ in range(4)]] for i in range(4096)))
# Explicit invalid ABI encodings.
assert p.admit_candidate(2,1,1,3,1,1,1,1,1,1,1,1,maxu,0)==0
assert p.admit_baseline(1,2,1,3,1,1,1,maxu,0)==0
assert p.diagnose(2,100,10,60,10,10)==0
# Prior synthetic full host controls compare native calls with reference at every decision.
print(json.dumps({'native_dso_sha256':Q.filehash(sys.argv[1]),'counts':counts,'total':sum(counts.values()),'invalid_abi_flags_rejected':3,'all_exact':True},indent=2))
