import random,json
R=random.Random(62507);B=65536
def digits(x,n):return [(abs(x)>>(16*i))&(B-1) for i in range(n)]
def direct(a,b,c,na,nb,nc):
 if len(c)<max(len(a),len(b)):return False
 l=r=0
 for i,z in enumerate(c):
  x=a[i] if i<len(a) else 0;y=b[i] if i<len(b) else 0
  l+=(1-na)*x+(1-nb)*y+nc*z;r+=na*x+nb*y+(1-nc)*z
  if l%B!=r%B:return False
  l//=B;r//=B
 return l==r
n=pos=bad=0
for k in (0,1,2,7,65,257):
 for _ in range(20):
  a=R.getrandbits(16*k)*(1 if R.randrange(2) else -1);b=R.getrandbits(16*k)*(1 if R.randrange(2) else -1)
  for sub in (False,True):
   c=a-b if sub else a+b;z=digits(c,k+1)
   assert direct(digits(a,k),digits(b,k),z,int(a<0),int(((-b if sub else b)<0)),int(c<0));n+=1;pos+=1
   z[R.randrange(len(z))]^=1
   assert not direct(digits(a,k),digits(b,k),z,int(a<0),int(((-b if sub else b)<0)),int(c<0));n+=1;bad+=1
print(json.dumps(dict(cases=n,valid=pos,altered=bad,scope='independent bigint signed addition/subtraction and exact digit cross-sum')))
