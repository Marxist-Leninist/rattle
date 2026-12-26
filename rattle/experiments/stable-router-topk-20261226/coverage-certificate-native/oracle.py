import random,struct,subprocess,hashlib,json,pathlib,sys,math
r=random.Random(277183)
elf=pathlib.Path(sys.argv[1]).resolve()
def enc(x):return x.to_bytes(5,'big')
def dec(w):return struct.unpack('>f',w.to_bytes(4,'big'))[0]
def rank(w,i):return (0x80000000+w if w<0x80000000 else 0x100000000-w)*256+255-i
def build(row,k,parts,claims,ids=None):
 n=len(row);ids=list(range(n)) if ids is None else ids
 assert len(claims)<=8
 return b''.join(map(enc,[n,k,len(parts)]+claims+[0]*(8-len(claims))+[x for p in parts for x in p]))+b''.join(enc(i)+enc(w)+bytes([m]) for i,(w,m) in zip(ids,row))
def ref(row,k,parts,claims,ids=None):
 n=len(row);assert len(claims)<=8
 if not 1<=k<=min(n,8) or not 1<=len(parts)<=256 or len(claims)!=k:return False
 cover=[]
 for a,b in parts:
  if a<0 or b<a or b>n:return False
  cover.extend(range(a,b))
 if cover!=list(range(n)):return False
 if ids is not None and ids!=list(range(n)):return False
 scored=[]
 for i,(w,m) in enumerate(row):
  if m not in (0,1) or not 0<=w<=0xffffffff:return False
  if m:
   x=dec(w)
   if not math.isfinite(x):return False
   scored.append((x,i))
 scored.sort(key=lambda q:(-q[0],q[1]))
 expected=[rank(row[i][0],i) for _,i in scored[:k]]
 return len(expected)==k and claims==expected
stats={};raw=[]
def test(row,k,parts,claims,label,ids=None,post=None,force=None):
 f=build(row,k,parts,claims,ids)
 expected=ref(row,k,parts,claims,ids) if force is None else force
 if post is not None:f=post(f)
 p=subprocess.run([str(elf)],input=f,capture_output=True,timeout=2)
 e=bytes([int(expected)]);assert p.returncode==0 and p.stdout==e and not p.stderr,(label,k,len(row),parts,claims,expected,p.stdout.hex(),p.returncode)
 raw.append([label,f.hex(),e.hex(),p.stdout.hex()])
 d=stats.setdefault(label,{'cases':0,'accept':0});d['cases']+=1;d['accept']+=int(expected)
def ranks(row):
 eligible=[(dec(w),i) for i,(w,m) in enumerate(row) if m==1 and math.isfinite(dec(w))]
 eligible.sort(key=lambda x:(-x[0],x[1]))
 return [rank(row[i][0],i) for _,i in eligible]
pool=[0,0x80000000,1,0x80000001,0x3f800000,0xbf800000,0x7f7fffff,0xff7fffff]
for n in list(range(1,33))+[63,64,65,127,128,129,255,256]:
 for k in range(1,min(n,8)+1):
  row=[(r.choice(pool),1 if r.randrange(4)>0 else 0) for _ in range(n)]
  if sum(m for _,m in row)<k:row[:k]=[(pool[i%len(pool)],1) for i in range(k)]
  order=ranks(row);claims=order[:k]
  cuts=[0]+sorted(r.randrange(n+1) for _ in range(min(n,5)))+[n];parts=list(zip(cuts,cuts[1:]))
  test(row,k,parts,claims,'true-partition')
  if len(order)>k:test(row,k,parts,sorted(claims[:-1]+[order[k]],reverse=True),'omitted-superior')
  if k>1:test(row,k,parts,claims[:-1]+[claims[0]],'duplicate-claim')
  if k>1:test(row,k,parts,list(reversed(claims)),'wrong-claim-order')
  test(row,k,parts,sorted([claims[0]+256]+claims[1:],reverse=True),'fabricated-score')
  if n>1:
   ids=list(range(n));ids[-1]=ids[0];test(row,k,parts,claims,'duplicate-row-id',ids)
   ids=list(range(n));ids.reverse();test(row,k,parts,claims,'wrong-row-order',ids)
   bad=[(0,n-1)];test(row,k,bad,claims,'missing-coverage')
   bad=[(0,n),(n-1,n)];test(row,k,bad,claims,'overlap')
   bad=[(0,0),(1,n)];test(row,k,bad,claims,'gap')
  # Visible invalid even in non-selected position; masked invalid permitted if enough remain.
  i=n-1;old=row[i];row[i]=(0x7fc00000,1);test(row,k,parts,claims,'visible-nan')
  row[i]=(0x7f800000,0);test(row,k,parts,ranks(row)[:k],'masked-inf')
  row[i]=old
  if k>1:
   # Distinct packed scores with same ID (not just identical duplicate).
   q=sorted([claims[0]+256]+[claims[0]]+claims[2:],reverse=True)
   test(row,k,parts,q,'duplicate-id-different-score')
n=256;row=[(0x7fc00000,0)]*n;row[-1]=(0x80000000,1);test(row,1,[(0,0),(0,255),(255,256)],ranks(row),'expert255-alone')
test(row,1,[(0,256)],ranks(row),'trailing',post=lambda f:f+b'\x00',force=False)
row=[(0,1),(0x80000000,1)];cl=ranks(row)
test(row,2,[(0,1),(1,2)],cl,'signed-zero-cross-partition')
f=build(row,2,[(0,1),(1,2)],cl)
for j in range(len(f)):
 test(row,2,[(0,1),(1,2)],cl,'truncated',post=lambda f,j=j:f[:j],force=False)
# Every row ID and every covered position exercised at full scale.
row=[(0,1)]*256;claims=ranks(row)[:8]
for i in range(256):
 ids=list(range(256));ids[i]=256
 test(row,8,[(0,128),(128,256)],claims,'outside-id-every-position',ids)
for u in range(1,256):
 test(row,8,[(0,u),(u,256)],claims,'every-cut')
 test(row,8,[(0,u),(u-1,256)],claims,'every-overlap')
 test(row,8,[(0,u),(u+1,256)],claims,'every-gap')
data=json.dumps(raw,separators=(',',':')).encode();pathlib.Path('frames.json').write_bytes(data)
result={'counts':stats,'total':len(raw),'accepts':sum(d['accept'] for d in stats.values()),'mismatches':0,'frames_sha256':hashlib.sha256(data).hexdigest(),'elf_sha256':hashlib.sha256(elf.read_bytes()).hexdigest()}
pathlib.Path('oracle.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
