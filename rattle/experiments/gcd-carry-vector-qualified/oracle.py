import random,json
R=random.Random(61425);B=65536;M=2**32
def pack(l,r):return l+M*r
def calc(rows):
 l=r=0
 for w in rows:
  a=w%M+l;b=w//M+r
  if a%B!=b%B:return False
  l=a//B;r=b//B
 return l==r
def independent(rows):
 l=r=0
 for w in reversed(rows):l=l*B+w%M;r=r*B+w//M
 return l==r
def digits(x,n):return [(x>>(16*i))&(B-1) for i in range(n)]
cases=eq=bad=large=0
for n in (0,1,2,3,8,64,257,1024):
 for i in range(30):
  a=R.getrandbits(16*n);b=R.getrandbits(16*n);c=R.randrange(a+b+1);d=a+b-c
  # same total, different addend pairing; padded n+1 limbs allow carries.
  aa,bb,cc,dd=(digits(v,n+1) for v in (a,b,c,d))
  rows=[pack(x+y,z+w) for x,y,z,w in zip(aa,bb,cc,dd)]
  assert calc(rows)==independent(rows)==True;cases+=1;eq+=1;large=max(large,(a+b).bit_length())
  k=R.randrange(n+1);rows[k]+=1
  assert calc(rows)==independent(rows)==False;cases+=1;bad+=1
  # Full range packed words (not limited to realistic digit sums).
  rows=[R.getrandbits(64) for _ in range(n)]
  assert calc(rows)==independent(rows);cases+=1
# Final carry mutant accepts this while low digit equal.
m1=[pack(B,0)];m2=[pack(1,0)]
assert not calc(m1) and not calc(m2)
print(json.dumps(dict(cases=cases,equal=eq,altered=bad,max_bits=large,final_carry_false_witness=m1,digit_false_witness=m2,scope='finite diagnostics; arbitrary list loop theorem separate')))
