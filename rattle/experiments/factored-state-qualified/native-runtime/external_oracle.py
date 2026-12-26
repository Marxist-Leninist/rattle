import hashlib,itertools,json,random,struct,subprocess,sys
from fractions import Fraction
from collections import Counter
from pathlib import Path
M=2**64-1
R=random.Random(82635)
exe=Path(sys.argv[1] if len(sys.argv)>1 else './factored_runtime.elf').resolve()
def sha(b):return hashlib.sha256(b).hexdigest()
def frame(op,*args):return struct.pack('>BQQQQ',op,*args)
def ref(p):
 if len(p)<33:return M
 op,a,b,c,d=struct.unpack('>BQQQQ',p[:33])
 if op<3:
  if not (1<=a<=65535 and 1<=b<=65535 and c<=1):return M
  dense=a*b
  fact=a+b
  return [dense*(1+c),fact+c*dense,int(fact<dense)][op]
 if op==3:
  if not (a<=1000 and max(b,c)<=10**6 and 1<=d<=10**6):return M
  return int(abs(Fraction(a)-Fraction(b*c,d))*d)
 if op==4:
  if not(a<=10**12 and 1<=b<=10**6 and c<=10**6 and 1<=d<=10**6):return M
  return int(Fraction(a,b)<=Fraction(c,d))
 return M
cases=[]
def add(k,o,*a):cases.append((k,frame(o,*a)))
for op,a,b,c in itertools.product(range(3),[0,1,2,3,4096,65535,65536,M],[0,1,2,3,4096,65535,65536,M],[0,1,2,M]):add('storage-extremes',op,a,b,c,0)
for a,b,c,d in itertools.product([0,1,1000,1001,M],[0,1,10**6,10**6+1],[0,1,10**6],[0,1,10**6,10**6+1]):add('residual-extremes',3,a,b,c,d)
for a,b,c,d in itertools.product([0,1,10**12,10**12+1],[0,1,10**6,10**6+1],[0,1,10**6,10**6+1],[0,1,10**6,10**6+1]):add('threshold-extremes',4,a,b,c,d)
for i in range(300):
 s,n,d=[R.randrange(1,10**6+1) for _ in range(3)]
 g=n*s//d
 for dx in (-1,0,1):
  if g+dx>=0:add('threshold-near',4,g+dx,s,n,d)
for i in range(256):
 add('residual-random',3,R.randrange(1001),R.randrange(10**6+1),R.randrange(10**6+1),R.randrange(1,10**6+1))
 add('storage-random',i%3,R.randrange(1,65536),R.randrange(1,65536),R.randrange(2),R.getrandbits(64))
for o in range(5):
 p=frame(o,2,3,1,5)
 for n in range(len(p)):cases.append(('truncated',p[:n]))
 cases.append(('trailing',p+b'extra'))
for o in (5,255):add('unknown',o,1,1,1,1)
panel=[]
for op,base,changed in [(0,[3,4,0,5],[5,6,1,6]),(1,[3,4,0,5],[5,6,1,6]),(2,[2,2,0,5],[3,3,1,6]),(3,[4,2,5,3],[5,3,6,4]),(4,[10,10,1,1],[11,9,0,2])]:
 original=frame(op,*base);cases.append(('panel-base',original))
 for i in range(4):
  q=base.copy();q[i]=changed[i];p=frame(op,*q)
  cases.append(('panel-variant',p));panel.append(dict(op=op,field=i,original=original.hex(),variant=p.hex(),changed=ref(original)!=ref(p)))
ill=Counter();outs=Counter();categories=Counter();records=[]
for k,p in cases:
 expect=ref(p)
 z=subprocess.run([exe],input=p,capture_output=True,timeout=2)
 assert z.returncode==0 and len(z.stdout)==8 and not z.stderr,(k,p.hex(),z.returncode,z.stderr)
 actual=int.from_bytes(z.stdout,'little')
 assert actual==expect,(k,p.hex(),actual,expect)
 categories[k]+=1;outs[actual]+=1
 if len(p)>=33 and expect!=M:
  o,a,b,c,d=struct.unpack('>BQQQQ',p[:33])
  if o==1 and c==0 and a!=expect:ill['factor_missing_column']+=1
  if o==3 and a*d<b*c and expect!=0:ill['gap_wrong_side']+=1
  if o==4 and a*d==b*c and expect==1:ill['strict_threshold']+=1
 records.append([k,p.hex(),z.stdout.hex()])
raw=json.dumps(records,separators=(',',':')).encode()
Path('frames.json').write_bytes(raw)
Path('oracle.json').write_text(json.dumps(dict(case_count=len(records),mismatches=0,category_counts=dict(categories),distinct_outputs=len(outs),invalid=outs[M],wrong_formulas=dict(ill),field_panel=panel,frame_log_sha256=sha(raw),elf_sha256=sha(exe.read_bytes()),fresh_process_per_frame=True),indent=2)+'\n')
print('frames',len(records),'distinct outputs',len(outs),'invalid',outs[M],'wrong',dict(ill))
