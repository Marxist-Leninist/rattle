import itertools,math,struct,subprocess,random,json,hashlib,sys
from collections import Counter
from pathlib import Path
M=2**64-1;MAX32=2**32-1;R=random.Random(789122)
exe=Path(sys.argv[1] if len(sys.argv)>1 else './topk_runtime.elf').resolve()
sha=lambda b:hashlib.sha256(b).hexdigest()
def f32(w):return struct.unpack('<f',struct.pack('<I',w))[0]
def finite(w):return 0<=w<=MAX32 and math.isfinite(f32(w))
def slot(w,m):return w<=MAX32 and m<=1 and (m==0 or finite(w))
def packet(op,*args):return struct.pack('>B10Q',op,*args,*([0]*(10-len(args))))
def rank4(n,k,words,masks,mutant=None):
 if not 1<=n<=4 or not 1<=k<=n:return None
 w=words[:n];m=masks[:n]
 if not all(slot(a,b) for a,b in zip(w,m)) or sum(m)<k:return None
 if mutant=='bad_mask' and any(not finite(a) for a in w):return None
 ids=[i for i,b in enumerate(m) if b and not(mutant=='omit0' and i==0)]
 if len(ids)<k:return None
 return sorted(ids,key=lambda i:(-f32(w[i]),-i if mutant=='reverse_tie' else i))[:k]
def packed(ids):
 if ids is None:return M
 return sum(v<<(8*i) for i,v in enumerate(ids+[255]*(4-len(ids))))
def reference(p):
 if len(p)<81:return M
 o,*a=struct.unpack('>B10Q',p[:81])
 if o==0:
  w,v,i,j,m,n=a[:6]
  if i>255 or j>255 or i==j or not slot(w,m) or not slot(v,n):return M
  if not m:return 2 if n else 0
  if not n:return 1
  return 1 if (f32(w)>f32(v) or (f32(w)==f32(v) and i<j)) else 2
 if o==1:return packed(rank4(a[0],a[1],a[2:6],a[6:10]))
 if o==2:
  w=a[0]
  if w>MAX32:return M
  # Independently compute sign + magnitude mapping, not floating order oracle.
  magnitude=w & 0x7fffffff
  return 0x80000000+(-magnitude if w & 0x80000000 else magnitude)
 if o==3:return int(finite(a[0]))
 if o in (4,5):
  r,e,rows,n=a[:4];cap=256 if o==4 else 8
  return r*n+e if rows<=1048576 and n<=cap and r<rows and e<n else M
 return M
cases=[]
def put(kind,op,*args):cases.append((kind,packet(op,*args)))
palette=[0,0x80000000,1,0x80000001,0x007fffff,0x807fffff,0x00800000,0x80800000,0x3f7fffff,0x3f800000,0x3f800001,0xbf800000,0x7f7fffff,0xff7fffff,0x7f800000,0xff800000,0x7fc00000,0xffc00000,0x7f800001,0xff800001]
for w,v,m,n in itertools.product(palette,palette,range(2),range(2)):
 i,j=(0,255) if (w^v)&1 else (255,0);put('pair_all_fp_edges_masks',0,w,v,i,j,m,n)
for w in palette+[MAX32,MAX32+1,M]:
 put('key_bits',2,w);put('finite_class',3,w)
for w in itertools.product([0,0x80000000,0x3f800000],repeat=4):
 for m in itertools.product(range(2),repeat=4):
  for k in range(1,5):put('all_four_ties_masks_k',1,4,k,*w,*m)
for pos,nf,m,k in itertools.product(range(4),[0x7fc00000,0xff800001,0x7f800000,0xff800000],itertools.product(range(2),repeat=4),range(1,5)):
 w=[0,0x80000000,0x3f800000,0xbf800000];w[pos]=nf;put('masked_visible_nonfinite_every_slot',1,4,k,*w,*m)
for n in range(1,4):
 for k in range(1,5):
  for m in itertools.product(range(2),repeat=n):
   put('padding_ignored',1,n,k,*([0x3f800000]*n+[M]*(4-n)),*m,*([M]*(4-n)))
for _ in range(512):
 w=[R.getrandbits(32) for i in range(4)];m=[R.randrange(2) for i in range(4)];n=R.randrange(1,5);k=R.randrange(1,5)
 put('random_four_raw',1,n,k,*w,*m)
 i,j=R.sample(range(256),2);put('random_pair_raw',0,*w[:2],i,j,*m[:2])
for op in (4,5):
 cap=256 if op==4 else 8
 for r,e,rows,n in itertools.product([0,1,1048575,1048576,M],[0,1,cap-1,cap,M],[0,1,1048576,1048577],[0,1,cap,cap+1]):
  put('address_boundaries',op,r,e,rows,n)
 for _ in range(100):
  rows=R.randrange(1,1048577);n=R.randrange(1,cap+1);put('address_random',op,R.randrange(rows),R.randrange(n),rows,n)
for a in [(0,0,1,1,1,1),(MAX32+1,0,1,2,0,1),(0,0,256,2,1,1),(0,0,0,2,2,1)]:put('invalid_pair',0,*a)
for n,k in [(0,1),(5,1),(4,0),(4,5),(M,1)]:put('invalid_shape',1,n,k,0,0,0,0,1,1,1,1)
for i in range(4):
 m=[1]*4;m[i]=2;put('invalid_mask',1,4,2,0,0,0,0,*m)
for op in range(6):
 p=packet(op,1,1,0,1,1,1,1,1,1,1)
 for i in range(81):cases.append(('truncated',p[:i]))
 cases.append(('trailing',p+b'trailing'))
put('unknown',255,1)
records=[];cats=Counter();outs=Counter();bad=Counter();selected=0;ties=0;valid_rows=0
for kind,p in cases:
 expected=reference(p)
 z=subprocess.run([exe],input=p,capture_output=True,timeout=2)
 assert z.returncode==0 and len(z.stdout)==8 and not z.stderr,(kind,p.hex(),z.returncode,z.stderr)
 actual=int.from_bytes(z.stdout,'little');assert actual==expected,(kind,p.hex(),actual,expected)
 cats[kind]+=1;outs[actual]+=1;records.append([kind,p.hex(),z.stdout.hex()])
 if len(p)>=81 and p[0]==1 and expected!=M:
  _,n,k,*v=struct.unpack('>B10Q',p[:81]);w,m=v[:4],v[4:]
  ids=rank4(n,k,w,m);assert len(ids)==k and len(set(ids))==k and all(0<=i<n and m[i]==1 for i in ids)
  unpacked=list(z.stdout[:4]);assert unpacked==ids+[255]*(4-k) and not any(z.stdout[4:])
  selected+=k;valid_rows+=1;ties+=int(any(f32(w[i])==f32(w[j]) for i,j in zip(ids,ids[1:])))
  for mut in ['reverse_tie','omit0','bad_mask']:bad[mut]+=packed(rank4(n,k,w,m,mut))!=expected
raw=json.dumps(records,separators=(',',':')).encode();Path('frames.json').write_bytes(raw)
out={'actual_frames':len(records),'mismatches':0,'distinct_outputs':len(outs),'invalid_sentinel':outs[M],'category_counts':dict(cats),'valid_selector_rows':valid_rows,'selected_indices':selected,'selected_tie_rows':ties,'independent_wrong_formula_controls':dict(bad),'frames_raw_sha256':sha(raw),'elf_sha256':sha(exe.read_bytes()),'scope':'actual native <=4-slot selector and pair comparator for indices 0..255, finite represented words and local bounded offsets; no original CUDA, pointer writes, GPU or speed qualification'}
Path('oracle.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
