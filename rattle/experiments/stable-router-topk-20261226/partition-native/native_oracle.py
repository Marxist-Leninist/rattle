import itertools, json, random, struct, subprocess, sys, hashlib, pathlib
r=random.Random(67491)
path=pathlib.Path(sys.argv[1]).resolve()
out=[]
stats={'arithmetic_frames':0,'status_frames':0,'merge_frames':0,'invalid_frames':0,'trees':0,'full_rows':0,'expert255':0,'selected_vs_omitted_pairs':0}
def frame(op,*xs):return bytes([op])+b''.join(x.to_bytes(5,'big') for x in xs)
def actual(f,expected,label):
 p=subprocess.run([str(path)],input=f,capture_output=True,timeout=2)
 e=b'\x00' if expected is None else b'\x01'+expected.to_bytes(5,'big')
 assert p.returncode==0 and p.stdout==e and not p.stderr,(label,f.hex(),expected,p.stdout.hex(),p.returncode)
 out.append([f.hex(),e.hex(),p.stdout.hex(),label]);stats[label]+=1
def decode(w):return struct.unpack('>f',w.to_bytes(4,'big'))[0]
def rank(w,i):return (0x80000000+w if w<0x80000000 else 0x100000000-w)*256+(255-i)
def merge(a,b,k):
 a,b=list(a),list(b);n=min(k,len(a)+len(b))
 ref=sorted(a+b,reverse=True)[:n];out=[]
 for j,v in enumerate(ref):
  f=frame(3,len(a),len(b),j,*(a+[0]*(8-len(a))),*(b+[0]*(8-len(b))))
  actual(f,v,'merge_frames');out.append(v)
 return out
for k in range(1,9):
 for a,b in [(0,0),(0,k),(k,0),(k-1,k-1),(k,k),(256,256),(256,0)]+[(r.randrange(257),r.randrange(257)) for _ in range(40)]:
  actual(frame(0,k,a,b), min(k,a+b)*256+min(k,min(k,a)+min(k,b)), 'arithmetic_frames')
 for n in (0,k-1,k,k+1,256):
  for bad in (0,1):actual(frame(1,k,n,bad),int(n>=k and not bad),'status_frames')
for a,b in itertools.product(range(2),repeat=2):actual(frame(2,a,b,0),a|b,'status_frames')
for na,nb in itertools.product(range(9),repeat=2):
 for k in (1,8):
  x=r.sample(range(1,1<<40),na+nb);a=sorted(x[:na],reverse=True);b=sorted(x[na:],reverse=True)
  merge(a,b,k)
pool=[0,0x80000000,1,0x80000001,0x3f800000,0xbf800000,0x7f7fffff,0xff7fffff]
for n in (1,7,8,9,15,16,17,31,32,33,63,64,65,127,128,255,256):
 for k in (1,min(8,n)):
  # Explicit globally indexed eligible candidates from independent float order.
  row=[r.choice(pool) for _ in range(n)];eligible=[i for i in range(n) if r.randrange(4)!=0]
  parts=[[] for _ in range(1+r.randrange(12))]+[[]]
  for i in eligible:parts[r.randrange(len(parts))].append(rank(row[i],i))
  parts=[sorted(p,reverse=True)[:k] for p in parts]
  while len(parts)>1:parts=[merge(parts[i],parts[i+1],k) if i+1<len(parts) else parts[i] for i in range(0,len(parts),2)]
  ids=[255-(v%256) for v in parts[0]]
  ref=sorted(eligible,key=lambda i:(-decode(row[i]),i))[:k]
  assert ids==ref
  stats['trees']+=1;stats['full_rows']+=n==256;stats['expert255']+=255 in ids
  stats['selected_vs_omitted_pairs']+=len(ids)*(len(eligible)-len(ids))
a=rank(0,255);assert merge([],[a],8)==[a];stats['expert255']+=1
for f in [b'',frame(0,0,0,0),frame(0,9,0,0),frame(0,1,257,0),frame(1,1,1,2),frame(2,1,2,0),frame(3,0,0,0),frame(3,9,0,0),frame(3,1,0,1),frame(4,0,0,0),frame(0,1,0,0)+b'\x00']:
 actual(f,None,'invalid_frames')
f=frame(3,1,1,0,*([1]*16))
for j in range(len(f)):actual(f[:j],None,'invalid_frames')
actual(f+b'\x00',None,'invalid_frames')
raw=json.dumps(out,separators=(',',':')).encode();pathlib.Path('native_frames.json').write_bytes(raw)
result={**stats,'total_frames':len(out),'exact_mismatch':0,'frames_sha256':hashlib.sha256(raw).hexdigest(),'elf_sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
pathlib.Path('native_oracle.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
