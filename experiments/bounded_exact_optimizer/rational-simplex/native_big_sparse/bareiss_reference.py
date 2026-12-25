"""Source-only research reference: exact fraction-free sparse-map basis solve.
Does not implement the complete revised simplex, choose entering columns, or
certify an LP by itself. Independent Fraction dense elimination checks it.
"""
from fractions import Fraction as F
from math import lcm
from random import Random
def fraction_free(A,B):
 n=len(A);p=len(B[0]);assert n and all(len(a)==n for a in A)
 M=[]
 for a,b in zip(A,B):
  v=list(map(F,a+b));scale=lcm(*(x.denominator for x in v))
  M.append({j:int(x*scale) for j,x in enumerate(v) if x})
 prev=1;updates=0
 for k in range(n-1):
  q=next((r for r in range(k,n) if M[r].get(k,0)),None)
  if q is None:raise ValueError('singular')
  M[k],M[q]=M[q],M[k];d=M[k][k]
  # Even zero eliminated entries still require Bareiss scaling by d/prev.
  # Union of input row and pivot nonzeros; no dense complement iteration.
  cols={j for j in M[k] if j>k}
  for r in range(k+1,n):
   f=M[r].get(k,0);out={}
   for j in (set(M[r])|cols if f else set(M[r])):
    if j<=k:continue
    v=d*M[r].get(j,0)-f*M[k].get(j,0)
    a,z=divmod(v,prev);assert z==0
    updates+=1
    if a:out[j]=a
   M[r]=out
  prev=d
 if not M[-1].get(n-1,0):raise ValueError('singular')
 X=[[F(0)]*p for _ in range(n)]
 for i in range(n-1,-1,-1):
  d=M[i][i]
  for j in range(p):X[i][j]=(F(M[i].get(n+j,0))-sum(F(v)*X[k][j] for k,v in M[i].items() if i<k<n))/d
 return X,updates
def dense_ref(A,B):
 n=len(A);p=len(B[0]);M=[list(map(F,a+b)) for a,b in zip(A,B)]
 for k in range(n):
  q=next((r for r in range(k,n) if M[r][k]),None)
  if q is None:raise ValueError('singular')
  M[k],M[q]=M[q],M[k];d=M[k][k];M[k]=[z/d for z in M[k]]
  for r in range(n):
   if r==k:continue
   f=M[r][k];M[r]=[x-f*y for x,y in zip(M[r],M[k])]
 return [r[n:] for r in M]
def main():
 rng=Random(125314);good=bad=updates=0
 for n in (2,3,5,8,12,20):
  for case in range(32):
   A=[[F(rng.randrange(-4,5),rng.randrange(1,5)) if rng.randrange(4)==0 else F(0) for j in range(n)] for i in range(n)]
   for i in range(n):A[i][i]+=10
   if case%8==0:A[0]=A[1][:]
   if case%5==0:A[0],A[-1]=A[-1],A[0]
   B=[[F(rng.randrange(-10,11),rng.randrange(1,5)) for j in range(3)] for i in range(n)]
   try:Y=dense_ref(A,B)
   except ValueError:
    try:fraction_free(A,B);assert False,'singular accepted'
    except ValueError:bad+=1
    continue
   X,u=fraction_free(A,B);assert X==Y
   assert all(sum(A[i][k]*X[k][j] for k in range(n))==B[i][j] for i in range(n) for j in range(3))
   good+=1;updates+=u
 print(dict(exact_nonsingular=good,singular_rejected=bad,integer_updates=updates))
if __name__=='__main__':main()
