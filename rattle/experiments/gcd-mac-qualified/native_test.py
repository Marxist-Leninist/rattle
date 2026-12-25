import ctypes as C, random,json
from pathlib import Path
lib=C.CDLL(str(Path('libmac.so').resolve()))
f=lib.sg_verify_mac
f.argtypes=[C.POINTER(C.c_uint16),C.c_size_t]*5+[C.c_uint64]*4
f.restype=C.c_uint64
def digits(x,n=None):
 x=abs(x); out=[]
 while x: out.append(x&65535); x>>=16
 if n is not None:
  assert len(out)<=n
  out += [0]*(n-len(out))
 return out
def run(a,b,p,old,new,signs=None):
 ds=[digits(a),digits(b)]
 ds += [digits(p,len(ds[0])+len(ds[1])),digits(old)]
 size=max(len(ds[2]),len(ds[3]),len(digits(new)))
 ds += [digits(new,size)]
 signs=signs or [int(a<0),int(b<0),int(old<0),int(new<0)]
 args=[]
 for d in ds: args.extend([(C.c_uint16*len(d))(*d),len(d)])
 return f(*args,*signs)
rng=random.Random(832451)
valid=wrong_product=wrong_out=wrong_sign=0
for n in [0,1,2,15,16,17,31,32,63,127,255,512,1024,4096,8192]:
 for i in range(12):
  a=rng.getrandbits(n)*rng.choice([-1,1]); b=rng.getrandbits(n)*rng.choice([-1,1])
  old=rng.getrandbits(2*n)*rng.choice([-1,1]); p=a*b; new=old+p
  assert run(a,b,p,old,new)==1; valid+=1
  if a and b:
   q=(abs(p)^1)*(1 if p>=0 else -1)
   assert run(a,b,q,old,old+q)==0; wrong_product+=1
   assert run(a,b,p,old,old+(-p))==0; wrong_sign+=1
  assert run(a,b,p,old,new+1)==0; wrong_out+=1
# independent direct polynomial Cauchy coefficient and cumulative MAC chain
steps=coeffs=invalid=0
for n,m in [(1,1),(3,5),(8,6),(16,11)]:
 A=[rng.randint(-2**256,2**256) for _ in range(n)]
 B=[rng.randint(-2**192,2**192) for _ in range(m)]
 for k in range(n+m-1):
  total=0
  for i,x in enumerate(A):
   if 0<=k-i<m:
    y=B[k-i]; p=x*y; v=total+p
    assert run(x,y,p,total,v)==1; steps+=1
    assert run(x,y,p,total,v+1)==0; invalid+=1
    total=v
  assert total==sum(x*y for i,x in enumerate(A) for j,y in enumerate(B) if i+j==k)
  coeffs+=1
out={'valid':valid,'wrong_product':wrong_product,'wrong_output':wrong_out,'wrong_sign':wrong_sign,'polynomial_coefficients':coeffs,'polynomial_mac_steps':steps,'polynomial_wrong_steps':invalid,'max_operand_bits':8192}
print(json.dumps(out,sort_keys=True))
Path('native-false-witnesses.json').write_text(json.dumps({'wrong_product':'2*3=7, old=1, next=8','wrong_sign':'-2*3 + 1 = 7','wrong_accumulation':'2*3 + 1 = 8'}))
assert run(2,3,7,1,8)==0
assert run(-2,3,-6,1,7)==0
assert run(2,3,6,1,8)==0
