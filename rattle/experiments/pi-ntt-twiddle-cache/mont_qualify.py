import ctypes as C,json,pathlib,statistics,time,random
P=pathlib.Path(__file__).resolve().parent
rows=json.loads((P/'mont-oracle.json').read_text());L=C.CDLL(str(P/'libmont.so'))
f=L.rattle_mont_rows;f.argtypes=[C.c_void_p,C.c_void_p,C.c_void_p,C.c_uint64,C.c_uint64,C.c_uint64];f.restype=C.c_uint64
def arr(v):return(C.c_uint32*len(v))(*v)
def call(a,b,out,p,mode):return f(C.addressof(a),C.addressof(b),C.addressof(out),len(a),p,mode)
for p,prime in enumerate((2013265921,1811939329)):
 rr=[r for r in rows if r['prime']==prime]
 a,b=arr([r['a'] for r in rr]),arr([r['b'] for r in rr]);A,B=arr([r['mont_a'] for r in rr]),arr([r['mont_b'] for r in rr]);out=arr([0]*len(a))
 assert call(a,b,out,p,0)==len(a) and list(out)==[r['decoded'] for r in rr]
 assert call(A,B,out,p,1)==len(a) and list(out)==[r['mont_product'] for r in rr]
 decoded=arr([0]*len(out));assert call(out,arr([1]*len(out)),decoded,p,1)==len(out)
 assert list(decoded)==[r["decoded"] for r in rr]
 print('NATIVE_MONT_EXACT',prime,len(rr))
 # Same count/representation inputs for raw arithmetic timing; outputs have different semantics, separately verified.
 rng=random.Random(12345+p);n=100000
 A=arr([rng.randrange(prime) for _ in range(n)]);B=arr([rng.randrange(prime) for _ in range(n)]);O=arr([0]*n)
 ri=pow(2**32,-1,prime);refs=[[(int(A[i])*int(B[i]))%prime for i in range(n)],[(int(A[i])*int(B[i])*ri)%prime for i in range(n)]]
 ts=[[],[]]
 for j in range(9):
  for mode in ([0,1] if j%2==0 else [1,0]):
   t=time.perf_counter_ns();assert call(A,B,O,p,mode)==n;ts[mode].append((time.perf_counter_ns()-t)/1e9);assert list(O)==refs[mode]
 print(json.dumps(dict(prime=prime,n=n,normal_s=statistics.median(ts[0]),mont_s=statistics.median(ts[1]),domain_conversion_excluded=True)))
