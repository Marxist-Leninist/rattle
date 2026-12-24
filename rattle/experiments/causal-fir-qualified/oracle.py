import random,hashlib,json,itertools,sys
from fractions import Fraction
from pathlib import Path
from collections import Counter
import numpy as np
src=Path('actual-train.py').read_bytes();sha=hashlib.sha256(src).hexdigest()
assert sha=='66143b97007c0c356826d2c09b7b8a509585f532ee898270e5b48660d725daa5'
text=src.decode();line1=next(x for x in text.splitlines() if x.startswith('i=np.arange(T)'));line2=next(x for x in text.splitlines() if x.startswith('L=np.maximum('))
# Execute only original matrix construction exact source lines, never train loop.
actual={'np':np,'T':64,'F':np.float32}
exec(line1+'\n'+line2,actual)
R=random.Random(178042);N=64;counts=Counter()
def oracle_coeff(width,i,j):
 return 0 if j>i else max(width-(i-j),0)
def oracle_row(width,i,x):
 terms=[(j,oracle_coeff(width,i,j)) for j in range(i+1)]
 den=sum(w for j,w in terms);return Fraction(sum(w*x[j] for j,w in terms),den),den
def closed(width,i,x):
 n=min(i+1,width)
 den2=n*(2*width-n+1)
 num2=2*sum((width-d)*x[i-d] for d in range(n))
 return num2,den2
for w in range(1,N+1):
 for i in range(N):
  coeff=[oracle_coeff(w,i,j) for j in range(N)]
  n=min(i+1,w);d=n*(2*w-n+1)
  assert sum(coeff)*2==d and d>0 and all(t==0 for t in coeff[i+1:]); counts['rows']+=1
  assert all((c==0)==(j>i or i-j>=w) for j,c in enumerate(coeff)); counts['slots']+=N
  x=[R.randrange(65536) for _ in range(N)];z,den=oracle_row(w,i,x);a,b=closed(w,i,x)
  assert Fraction(a,b)==z and b==2*den;counts['exact_rationals']+=1
  y=x[:];y[i+1:]=[65535-x[t] for t in range(i+1,N)];assert closed(w,i,y)==(a,b);counts['future_mutations']+=1
  y=x[:];y[:max(0,i-w+1)]=[65535-x[t] for t in range(max(0,i-w+1))];assert closed(w,i,y)==(a,b);counts['tail_mutations']+=1
  assert closed(w,i,[65535]*N)[0]==65535*b;counts['constant_normalization']+=1
  # Explicit bad candidate observably changes a future/tail or normalization result.
  if i+1<N:assert 1!=coeff[i+1];counts['future_mutant']+=1
  if i>=w:assert 1!=coeff[i-w];counts['tail_mutant']+=1
  assert b+1!=sum(coeff)*2;counts['normalization_mutant']+=1
# Actual recorded FP32 matrices and gated mix compared against independent direct
# scalar/reference FP64. T64/W128 as recorded, no learned parameters available.
rng=np.random.default_rng(178042);v=rng.normal(size=(64,128)).astype(np.float32)
q=rng.normal(size=(64,128)).astype(np.float32);k=rng.normal(size=(64,128)).astype(np.float32)
sq=np.float32(np.sqrt(128));a=1/(1+np.exp(-q*k/sq));loc=actual['L']@v;far=actual['H']@v;mix=a*loc+(1-a)*far
reference=[]
max_matrix_roundoff=0.
for width,key in ((8,'L'),(64,'H')):
 exact=np.array([[float(Fraction(oracle_coeff(width,i,j),sum(oracle_coeff(width,i,h) for h in range(N)))) for j in range(N)] for i in range(N)],dtype=np.float64)
 max_matrix_roundoff=max(max_matrix_roundoff,float(np.max(np.abs(actual[key].astype(np.float64)-exact))))
 reference.append(exact@v.astype(np.float64))
ar=1/(1+np.exp(-q.astype(np.float64)*k.astype(np.float64)/np.sqrt(128)));ref=ar*reference[0]+(1-ar)*reference[1]
err=float(np.max(np.abs(mix.astype(np.float64)-ref))); assert err<2e-6
# Check actual full mix causality independent of integer model. Query/key gates
# are row-local and V from future changed with no historical rows changed.
for i in range(N):
 vv=v.copy();qq=q.copy();kk=k.copy();vv[i+1:]+=17;qq[i+1:]-=8;kk[i+1:]+=4
 aa=1/(1+np.exp(-qq*kk/sq));new=aa*(actual['L']@vv)+(1-aa)*(actual['H']@vv)
 assert np.array_equal(new[:i+1],mix[:i+1]);counts['actual_fp32_future_prefix_cases']+=1
# Local impulse at distance8 is zero, wide remains nonzero; exact kernel tails.
for i in range(8,N):
 assert actual['L'][i,i-8]==0 and actual['H'][i,i-8]>0;counts['actual_local_tail_cases']+=1
# Native oracle only after qualified build, exact integer ABI via slices.
if '--native' in sys.argv:
 import ctypes as C
 lib=C.CDLL(str(Path('libfir_native.so').resolve()));U=C.c_uint64;H=C.c_uint16;P=C.POINTER
 weight=lib.sg_fir_weight;weight.argtypes=[U,U,U];weight.restype=U
 den=lib.sg_fir_den2;den.argtypes=[U,U];den.restype=U
 row=lib.sg_fir_row_u16;row.argtypes=[P(H),C.c_size_t,U,U,P(U),C.c_size_t];row.restype=U
 r=random.Random(178042)
 for w in range(1,N+1):
  for i in range(N):
   x=[r.randrange(65536) for _ in range(N)];arr=(H*N)(*x);out=(U*2)(0,0);ex=closed(w,i,x)
   assert den(w,i)==ex[1] and row(arr,N,w,i,out,2)==1 and tuple(out)==ex
   counts['native_rows']+=1
   for j in range(N):
    assert weight(w,i,j)==oracle_coeff(w,i,j);counts['native_slots']+=1
 for w,i,j in ((0,0,0),(65,0,0),(1,64,0),(1,0,64)):
  assert weight(w,i,j)==2**64-1
 for w,i,n,outn in ((0,0,64,2),(65,0,64,2),(8,64,64,2),(8,3,3,2),(8,0,64,1)):
  out=(U*2)(1234,5678);assert row((H*N)(),n,w,i,out,outn)==0 and list(out)==[1234,5678];counts['native_invalid']+=1
print(json.dumps(dict(scope='actual FP32 kernel source + independent exact rational FIR, not full model proof',source_sha256=sha,max_matrix_roundoff=max_matrix_roundoff,max_gated_mix_error=err,counts=dict(counts)),sort_keys=True))
