"""Bounded distinct basis-factorization benchmark, not complete revised simplex."""
from bareiss_reference import *
import time, json,statistics
rng=Random(125315)
rows=[]
for n in (20,40,50,60):
 for rep in range(3):
  A=[[F(rng.randrange(-5,6),rng.randrange(1,5)) if rng.randrange(8)==0 else F(0) for j in range(n)] for i in range(n)]
  for i in range(n):A[i][i]+=20
  B=[[F(rng.randrange(-10,11),rng.randrange(1,5)) for j in range(3)] for i in range(n)]
  t=time.perf_counter();X,u=fraction_free(A,B);tf=time.perf_counter()-t
  t=time.perf_counter();Y=dense_ref(A,B);td=time.perf_counter()-t
  assert X==Y and all(sum(A[i][k]*X[k][j] for k in range(n))==B[i][j] for i in range(n) for j in range(3))
  rows.append(dict(n=n,rep=rep,fraction_free_seconds=tf,dense_fraction_seconds=td,integer_updates=u,nnz=sum(bool(v) for row in A for v in row)))
print(json.dumps(rows,indent=2))
print(dict(cases=len(rows),fraction_free_seconds=sum(z['fraction_free_seconds'] for z in rows),dense_fraction_seconds=sum(z['dense_fraction_seconds'] for z in rows),median_ratio=statistics.median(z['dense_fraction_seconds']/z['fraction_free_seconds'] for z in rows)))
