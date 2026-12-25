"""Explicit native LP producer, exact independent per-relaxation check, Python B&B.
No hidden floating point; fixed rational overflow yields resource abstention.
"""
from fractions import Fraction as F
import subprocess,struct,pathlib
import simplex as S,check as C
MAG=(1<<60)-1
class Native:
 def __init__(self,path='./native/rational-simplex',cells=250000):
  self.p=subprocess.Popen([path],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE);self.cells=cells;self.calls=[]
 def close(self):
  self.p.stdin.close();assert self.p.wait(timeout=20)==0
 def __call__(self,m,box,B):
  n=len(m['c']);mr=len(m['A']);b=bytearray(struct.pack('<BHHIII',1,n,mr,min(100000,max(0,B.pivots-B.used_pivots)),min(100000000,max(0,B.ops-B.used_ops)),self.cells))
  def fraction(x):
   if abs(x.numerator)>MAG or x.denominator>MAG:raise S.Limit('native input rational outside representable range')
   return struct.pack('<qQ',x.numerator,x.denominator)
  try:
   for c,(l,u) in zip(m['c'],box):b+=fraction(c)+fraction(l)+fraction(u)
   for r,rhs in zip(m['A'],m['b']):
    b+=fraction(rhs)+struct.pack('<H',len(r))
    for i,v in sorted(r.items()):b+=struct.pack('<H',i)+fraction(v)
  except S.Limit as e:
   self.calls.append(dict(status='unknown',reason=str(e)));return dict(status='unknown',reason=str(e))
  self.p.stdin.write(struct.pack('<I',len(b))+b);self.p.stdin.flush();h=self.p.stdout.read(4);assert len(h)==4
  size=struct.unpack('<I',h)[0];assert 1<=size<=2000000
  a=self.p.stdout.read(size);assert len(a)==size
  if a==b'\x01':raise RuntimeError('native rejected valid canonical input')
  assert len(a)>=35 and a[0]==0
  status,reason=a[1:3];piv,ops,cells,peak=struct.unpack_from('<QQQQ',a,3)
  assert piv<=max(0,B.pivots-B.used_pivots) and ops<=max(0,B.ops-B.used_ops)
  assert cells<=self.cells and peak<=MAG
  B.used_pivots+=piv;B.used_ops+=ops;B.max_fill=max(B.max_fill,cells);B.max_bits=max(B.max_bits,peak.bit_length())
  info=dict(status=status,reason=reason,pivots=piv,charged_rational_ops=ops,dense_cells=cells,normalized_peak=peak);self.calls.append(info)
  pos=35
  def rat():
   nonlocal pos
   num,den=struct.unpack_from('<qQ',a,pos);pos+=16;assert 0<den<=MAG and abs(num)<=MAG
   z=F(num,den);assert z.numerator==num and z.denominator==den
   return z
  if status==0:
   assert reason and pos==len(a)
   return dict(status='unknown',reason={1:'native rational overflow',2:'native unexpected arithmetic state',3:'native operation limit',4:'native malformed',5:'native cell cap',6:'native pivot cap'}.get(reason,str(reason)))
  assert reason==0 and status in (1,2)
  if status==1:
   x=[rat() for _ in range(n)];y=[rat() for _ in range(mr+2*n)]
   r=dict(status='optimal',x=x,objective=S.val(m,x),certificate={'dual':y})
  else:
   y=[rat() for _ in range(mr+2*n)];r=dict(status='infeasible',certificate={'farkas':y})
  assert pos==len(a);C.lp(m,r,box);return r
