import random,json
R=random.Random(62506);B=65536
def digits(x,n):return [(x>>(16*i))&(B-1) for i in range(n)]
def val(x):
 r=0
 for v in reversed(x):r=r*B+v
 return r
def cert(a,b,z):
 if len(z)!=len(a)+len(b):return False
 carry=0
 for k,got in enumerate(z):
  c=sum(x*b[k-i] for i,x in enumerate(a) if 0<=k-i<len(b));v=c+carry
  if got!=v%B:return False
  carry=v//B
 return carry==0
n=pos=neg=0
for i,j in ((0,0),(0,3),(3,0),(1,1),(2,3),(7,11),(31,17),(128,127)):
 for k in range(8):
  a=[R.randrange(B) for _ in range(i)];b=[R.randrange(B) for _ in range(j)]
  z=digits(val(a)*val(b),i+j)
  assert cert(a,b,z);n+=1;pos+=1
  if z:
   zz=z[:];zz[R.randrange(len(z))]^=1;assert not cert(a,b,zz);n+=1;neg+=1
   assert not cert(a,b,z[:-1]);n+=1;neg+=1
  assert not cert(a,b,z+[0]);n+=1;neg+=1
print(json.dumps(dict(cases=n,valid=pos,altered_or_shape=neg,scope='independent exact integer product versus every Cauchy/carry normalized output digit')))
