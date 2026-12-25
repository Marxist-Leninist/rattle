import pathlib,sys,random,struct,subprocess
from fractions import Fraction as F
sys.path.insert(0,'../..');from native_big_backend import wire
R=random.Random(779122)
p=subprocess.Popen(['./arith-oracle'],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
def call(b):
 p.stdin.write(struct.pack('<I',len(b))+b);p.stdin.flush();n=struct.unpack('<I',p.stdout.read(4))[0];return p.stdout.read(n)
def read(b):
 assert b[0]==0
 sign,n,d=struct.unpack_from('<BHH',b,1);pos=6
 z=[struct.unpack_from('<I',b,pos+4*i)[0] for i in range(n+d)];assert len(b)==pos+4*(n+d)
 a=sum(x<<(32*i) for i,x in enumerate(z[:n]))*(-1 if sign else 1);c=sum(x<<(32*i) for i,x in enumerate(z[n:]));v=F(a,c);assert v.numerator==a and v.denominator==c;return v
count=0
for bits in (16,64,96,128,256,512):
 for j in range(32):
  vals=[F(R.getrandbits(bits)*(-1 if R.randrange(2) else 1),R.getrandbits(bits)|1) for _ in range(2)];a,b=vals
  for op in range(5):
   if op==3 and b==0:continue
   res=call(struct.pack('<BH',op,2048)+wire(a)+wire(b))
   if op==4:assert len(res)==2 and struct.unpack('<b',res[1:])[0]==(a>b)-(a<b)
   else:
    exp=[lambda:a+b,lambda:a-b,lambda:a*b,lambda:a/b][op]();assert read(res)==exp,(bits,op,a,b,res[:1])
   count+=1
# Worst carry, >64-bit quotient, zero, signed denominator normalization.
for a,b in [(F((1<<64)-1),F((1<<64)-1)),(F(1<<400,3),F(1<<190,7)),(F(0),F(-2,3))]:
 for op in range(4):
  res=call(struct.pack('<BH',op,2048)+wire(a)+wire(b));assert read(res)==[lambda:a+b,lambda:a-b,lambda:a*b,lambda:a/b][op]();count+=1
# Actual arithmetic cap and divide-by-zero are explicit; no approximation.
assert call(struct.pack('<BH',2,64)+wire(F(1<<63))+wire(F(4)))==b'\x01'
assert call(struct.pack('<BH',3,64)+wire(F(1))+wire(F(0)))==b'\x02'
p.stdin.close();assert p.wait()==0
print(count,'exact native arbitrary-limb rational operations, 2 cap/domain controls')
