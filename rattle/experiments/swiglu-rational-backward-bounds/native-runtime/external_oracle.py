import decimal,hashlib,itertools,json,random,struct,subprocess,sys
from pathlib import Path
from collections import Counter
from fractions import Fraction as F
D=decimal.Decimal
decimal.getcontext().prec=60
R=random.Random(56271)
M=(1<<64)-1
MAX=(65536,20,16,16,7)
exe=Path(sys.argv[1] if len(sys.argv)>1 else './swiglu_runtime.elf').resolve()
def sha(b):return hashlib.sha256(b).hexdigest()
def frame(o,*a):return struct.pack('>BQQQQQ',o,*a)
def pack(n):return 2*abs(n)+int(n<0)
def independent_derivatives(q,x,g,u,flags):
 s=F(q,65536)
 xx=-x if flags&1 else x
 gg=-g if flags&2 else g
 uu=-u if flags&4 else u
 return uu*gg*(s+xx*s*(1-s)),uu*xx*s
def ref(p):
 if len(p)<41:return M
 o,q,x,g,u,flags=struct.unpack('>BQQQQQ',p[:41])
 if o>3 or any(a>b for a,b in zip((q,x,g,u,flags),MAX)):return M
 if o==0:
  return int(F(u*g)*(F(q,65536)+x*F(q,65536)*(1-F(q,65536)))*65536**2)
 if o==3:return q*(65536-q)
 dx,dg=independent_derivatives(q,x,g,u,flags)
 v=(dx*65536**2 if o==1 else dg*65536)
 assert v.denominator==1
 return pack(v.numerator)
cases=[]
def add(k,o,*a):cases.append((k,frame(o,*a)))
for o,q,flags,(x,g,u) in itertools.product(range(4),[0,1,32767,32768,32769,65535,65536],range(8),[(0,0,0),(1,0,16),(1,16,0),(1,16,16),(2,3,4),(20,16,16)]):
 add('sign-boundary',o,q,x,g,u,flags)
for i in range(400):
 a=[R.randrange(m+1) for m in MAX]
 for o in range(4):add('random-valid',o,*a)
# Exact crossing a=b for negative x: q=0 or q=65536-65536/x (integer divisors).
for x in (1,2,4,8,16):
 q=65536-65536//x
 for d in (-1,0,1):
  if 0<=q+d<=65536:
   for f in (1,3,5,7):add('derivative-zero-crossing',1,q+d,x,16,16,f)
for o,i in itertools.product(range(4),range(5)):
 for bad in (MAX[i]+1,2**32,2**63,M):
  a=[32768,4,3,2,7];a[i]=bad;add('invalid-bound',o,*a)
for o in range(4):
 p=frame(o,32768,4,3,2,7)
 for i in range(41):cases.append(('truncated',p[:i]))
 cases.append(('trailing',p+b'extra'))
for o in (4,255):add('unknown-op',o,32768,4,3,2,7)
panel=[]
for o in range(4):
 a=[32768,4,3,2,0];p=frame(o,*a);cases.append(('panel-base',p))
 for i,v in enumerate((32769,5,4,3,7)):
  b=a.copy();b[i]=v;q=frame(o,*b);cases.append(('panel-variant',q));panel.append(dict(op=o,field=i,base=p.hex(),variant=q.hex(),changed=ref(p)!=ref(q)))
# Separate real sigmoid vs q-rounded reference, not actual SFU or FP32 GPU.
quant=[]
for x,g,u in itertools.product(range(-20,21),(-16,0,16),(-16,0,16)):
 s=1/(1+D(-x).exp());q=int((D(65536)*s).to_integral_value(rounding=decimal.ROUND_HALF_EVEN))
 flags=int(x<0)+2*int(g<0)+4*int(u<0)
 dx,dg=independent_derivatives(q,abs(x),abs(g),abs(u),flags)
 rd=D(u*g)*(s+D(x)*s*(1-s));rg=D(u*x)*s
 quant.append((abs(D(dx.numerator)/D(dx.denominator)-rd),abs(D(dg.numerator)/D(dg.denominator)-rg)))
 for o in (1,2):add('rounded-real-sigmoid',o,q,abs(x),abs(g),abs(u),flags)
records=[];outs=Counter();cats=Counter();wrong=Counter();negative=Counter();zero=Counter()
for k,p in cases:
 expect=ref(p)
 z=subprocess.run([exe],input=p,capture_output=True,timeout=2)
 assert z.returncode==0 and len(z.stdout)==8 and not z.stderr,(k,p.hex(),z.returncode,z.stderr)
 actual=int.from_bytes(z.stdout,'little')
 assert actual==expect,(k,p.hex(),actual,expect)
 cats[k]+=1;outs[actual]+=1;records.append([k,p.hex(),z.stdout.hex()])
 if expect!=M:
  o,q,x,g,u,flags=struct.unpack('>BQQQQQ',p[:41]);ss=F(q,65536)
  xx=-x if flags&1 else x;gg=-g if flags&2 else g;uu=-u if flags&4 else u
  if o in (1,2):negative[o]+=actual%2;zero[o]+=actual==0
  if o==1:
   wrong['omit_sigmoid_prime']+=pack(int(uu*gg*ss*65536**2))!=expect
   wrong['ignore_negative_x_derivative']+=pack(int(uu*gg*(ss+x*ss*(1-ss))*65536**2))!=expect
   wrong['lose_gate']+=pack(int(uu*(ss+xx*ss*(1-ss))*65536**2))!=expect
  if o==2:
   wrong['lose_q']+=pack(uu*xx)!=expect
   wrong['ignore_xsign']+=pack(int(uu*x*ss*65536))!=expect
raw=json.dumps(records,separators=(',',':')).encode();Path('frames.json').write_bytes(raw)
r=dict(cases=len(records),mismatches=0,distinct_outputs=len(outs),invalid=outs[M],category_counts=dict(cats),negative_signed_outputs=negative,zero_signed_outputs=zero,wrong_formula_detected=wrong,field_panel=panel,frames_raw_sha256=sha(raw),elf_sha256=sha(exe.read_bytes()),fresh_process_per_case=True,real_sigmoid_quantization_reference=dict(cases=len(quant),max_abs_dx=str(max(a for a,b in quant)),max_abs_dgate=str(max(b for a,b in quant)),scope='60-digit decimal real sigmoid rounded to Q16, exact derivative surrogate compared with smooth real target; not an SFU/FP32 device test or universal error bound'))
Path('oracle.json').write_text(json.dumps(r,indent=2)+'\n')
print('frames',len(records),'outputs',len(outs),'invalid',outs[M],'negative',dict(negative),'zero',dict(zero),'wrong',dict(wrong),'quantization',r['real_sigmoid_quantization_reference'])
