"""Version-2 native arbitrary-width limb rational LP wire and independent certificate check.
Resource units are charged limb steps (not Python rational op counts), explicit bit/cell cap.
"""
from fractions import Fraction as F
import subprocess,struct
import simplex as S,check as C
def wire(x):
 n=abs(x.numerator);d=x.denominator
 def limbs(v):
  a=[]
  while v:a.append(v&0xffffffff);v>>=32
  return a
 a=limbs(n);b=limbs(d)
 if len(a)>128 or len(b)>128:raise S.Limit('input exceeds version2 4096-bit wire cap')
 return struct.pack('<BHH',int(x<0),len(a),len(b))+b''.join(struct.pack('<I',z) for z in a+b)
class WarmNative:
 def __init__(self,path='./native_warm_stage/rational-simplex-warm',cells=250000,bitcap=512):
  self.p=subprocess.Popen([path],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE);self.cells=cells;self.bitcap=bitcap;self.calls=[]
 def close(self):
  self.p.stdin.close();assert self.p.wait(timeout=20)==0
 def __call__(self,m,box,B,eligible):
  n=len(m['c']);mr=len(m['A']);pc=min(100000,max(0,B.pivots-B.used_pivots));oc=min(100000000,max(0,B.ops-B.used_ops))
  b=bytearray(struct.pack('<BHHIIIH',3,n,mr,pc,oc,self.cells,self.bitcap))
  try:
   for c,(l,u) in zip(m['c'],box):b+=wire(c)+wire(l)+wire(u)
   for r,rhs in zip(m['A'],m['b']):
    b+=wire(rhs)+struct.pack('<H',len(r))
    for i,v in sorted(r.items()):b+=struct.pack('<H',i)+wire(v)
  except S.Limit as e:self.calls.append(dict(status='unknown',reason=str(e)));return dict(status='unknown',reason=str(e))
  assert len(eligible)<=mr+2*n and len(set(eligible))==len(eligible) and all(0<=i<mr+2*n for i in eligible)
  b+=struct.pack('<H',len(eligible))+b''.join(struct.pack('<H',i) for i in eligible)
  if len(b)>2000000:return dict(status='unknown',reason='wire cap')
  self.p.stdin.write(struct.pack('<I',len(b))+b);self.p.stdin.flush();h=self.p.stdout.read(4);assert len(h)==4
  size=struct.unpack('<I',h)[0];assert 1<=size<=2000000
  a=self.p.stdout.read(size);assert len(a)==size
  if a==b'\x01':raise RuntimeError('native big rejected valid canonical input')
  assert len(a)>=35 and a[0]==0
  status,reason=a[1:3];piv,ops,cells,peakbits=struct.unpack_from('<QQQQ',a,3)
  assert piv<=pc and ops<=oc and cells<=self.cells
  B.used_pivots+=piv;B.used_ops+=ops;B.max_fill=max(B.max_fill,cells);B.max_bits=max(B.max_bits,peakbits)
  info=dict(status=status,reason=reason,pivots=piv,charged_limb_steps=ops,dense_cells=cells,normalized_peak_bits=peakbits);self.calls.append(info)
  pos=35
  def rat():
   nonlocal pos
   sign,nn,dn=struct.unpack_from('<BHH',a,pos);pos+=5
   assert sign<=1 and 0<=nn<=128 and 1<=dn<=128
   aa=[struct.unpack_from('<I',a,pos+4*i)[0] for i in range(nn)];pos+=4*nn
   dd=[struct.unpack_from('<I',a,pos+4*i)[0] for i in range(dn)];pos+=4*dn
   assert (nn==0 or aa[-1]) and dd[-1] and (nn or not sign)
   x=sum(z<<(32*i) for i,z in enumerate(aa))*(-1 if sign else 1);y=sum(z<<(32*i) for i,z in enumerate(dd))
   r=F(x,y);assert r.numerator==x and r.denominator==y and max(abs(x).bit_length(),y.bit_length())<=self.bitcap
   return r
  if status==0:
   assert reason and pos==len(a)
   return dict(status='unknown',reason={1:'native big bit cap',2:'native big unexpected arithmetic state',3:'native big limb-operation cap',4:'native big malformed',5:'native big cell/byte cap',6:'native big pivot cap',7:'candidate not exact certificate'}.get(reason,str(reason)))
  assert reason==0 and status in (1,2)
  if status==1:
   x=[rat() for _ in range(n)];y=[rat() for _ in range(mr+2*n)];r=dict(status='optimal',x=x,objective=S.val(m,x),certificate={'dual':y})
  else:
   y=[rat() for _ in range(mr+2*n)];r=dict(status='infeasible',certificate={'farkas':y})
  assert pos==len(a);C.lp(m,r,box);return r
