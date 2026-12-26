import itertools,math,struct,subprocess,random,json,hashlib,sys
from collections import Counter
from pathlib import Path
R=random.Random(980212)
exe=Path(sys.argv[1] if len(sys.argv)>1 else './topk_stream.elf').resolve()
sha=lambda b:hashlib.sha256(b).hexdigest()
BAD=b'\0'+b'\xff'*8
def f32(w):return struct.unpack('<f',struct.pack('<I',w))[0]
def packet(n,k,ws,ms):return struct.pack('>QQ',n,k)+b''.join(struct.pack('>IB',w,m)for w,m in zip(ws,ms))
def oracle(p,mut=None):
 if len(p)<16:return BAD,None
 n,k=struct.unpack_from('>QQ',p)
 if not 1<=n<=256 or not 1<=k<=min(8,n) or len(p)!=16+5*n:return BAD,None
 row=[struct.unpack_from('>IB',p,16+5*i) for i in range(n)]
 if any(m not in (0,1) or m and not math.isfinite(f32(w)) for w,m in row):return BAD,None
 if mut=='reject_masked_nonfinite' and any(not math.isfinite(f32(w)) for w,m in row):return BAD,None
 ids=[i for i,(w,m) in enumerate(row) if m and not(mut=='omit_expert255' and i==255)]
 if len(ids)<k:return BAD,None
 selected=sorted(ids,key=lambda i:(-f32(row[i][0]),-i if mut=='reverse_tie' else i))[:k]
 return b'\1'+bytes(selected)+b'\xff'*(8-k),(row,selected)
cases=[]
def add(cat,n,k,ws,ms):cases.append((cat,packet(n,k,ws,ms)))
# Every valid N and K: all equal signed zeros, stable lower index.
for n in range(1,257):
 for k in range(1,min(8,n)+1):
  add('every_n_k_signed_zero_tie',n,k,[0 if i%2 else 0x80000000 for i in range(n)],[1]*n)
# More than four slots: exhaust all 256 masks of an eight-way adversarial score set.
edges=[0x80000000,0,0x3f800000,0x3f800000,0xbf800000,1,0x80000001,0x7f7fffff]
for m in itertools.product(range(2),repeat=8):
 for k in (1,4,8):add('eight_expert_exhaustive_masks',8,k,edges,m)
for n in [1,7,8,9,16,31,32,63,64,127,128,254,255,256]:
 for k in range(1,min(8,n)+1):
  ups=[struct.unpack('<I',struct.pack('<f',float(i)-128))[0] for i in range(n)]
  add('ascending',n,k,ups,[1]*n);add('descending',n,k,ups[::-1],[1]*n)
  add('sparse_late_winners',n,k,[0x7f7fffff if i>=n-k else 0xbf800000 for i in range(n)],[int(i>=n-k) for i in range(n)])
# Every physical slot of full row, masked and visible nonfinite variants.
for pos in range(256):
 for nf in (0x7fc00000,0xff800001,0x7f800000,0xff800000):
  ws=[0x3f800000]*256;ws[pos]=nf
  for visible in (0,1):
   ms=[1]*256;ms[pos]=visible
   add('every_slot_nonfinite_mask',256,8,ws,ms)
# Explicit highest expert 255 is a valid index; payload all 255 is disambiguated by status.
p255=packet(256,1,[0]*255+[0x7f7fffff],[0]*255+[1])
assert oracle(p255)[0]==b'\1'+b'\xff'*8
cases.append(('expert255_status',p255))
add('all_masked',256,1,[0x7fc00000]*256,[0]*256)
add('insufficient',256,8,[0]*256,[0]*249+[1]*7)
for n,k in [(0,1),(257,1),(2,0),(256,9),(7,8),(2**64-1,1),(256,2**64-1)]:
 add('invalid_header',n,k,[],[])
for pos in [0,1,127,255]:
 ms=[1]*256;ms[pos]=2;add('bad_mask_full_row',256,8,[0]*256,ms)
full=packet(256,8,[0x3f800000]*256,[1]*256)
for i in range(len(full)):cases.append(('every_truncation_full_row',full[:i]))
for tail in [b'\0',b'\xff',b'extra']:cases.append(('trailing_invalid',full+tail))
palette=[0,0x80000000,1,0x80000001,0x007fffff,0x807fffff,0x00800000,0x80800000,0x3f7fffff,0x3f800000,0x3f800001,0xbf800000,0x7f7fffff,0xff7fffff,0x7f800000,0xff800000,0x7fc00000,0xffc00000,0x7f800001,0xff800001]
for i in range(512):
 n=R.randrange(5,257);k=R.randrange(1,min(8,n)+1)
 ws=[R.choice(palette) if R.randrange(4)!=0 else R.getrandbits(32) for _ in range(n)]
 ms=[int(R.random()<.7 and math.isfinite(f32(w))) for w in ws]
 if i%4==0:ms[R.randrange(n)]=1
 add('random_raw_words',n,k,ws,ms)
records=[];category=Counter();invalid=0;valid=0;selected_count=0;tie_rows=0;omit_checks=0;wrong=Counter();valid_by_n=Counter();valid_by_k=Counter();expert255=0
for cat,p in cases:
 exp,detail=oracle(p)
 z=subprocess.run([exe],input=p,capture_output=True,timeout=2)
 assert z.returncode==0 and len(z.stdout)==9 and not z.stderr,(cat,len(p),z.returncode,z.stderr)
 assert z.stdout==exp,(cat,p[:40].hex(),z.stdout.hex(),exp.hex())
 category[cat]+=1;records.append([cat,p.hex(),z.stdout.hex()])
 if detail is None:invalid+=1;assert z.stdout==BAD;continue
 row,ids=detail;n=len(row);k=len(ids);actual=list(z.stdout[1:1+k])
 assert len(set(actual))==k and all(0<=i<n and row[i][1]==1 for i in actual)
 assert list(z.stdout[1+k:])==[255]*(8-k)
 # Independent pairwise rank domination: every returned expert outranks every omitted visible expert.
 rank=lambda i:(-f32(row[i][0]),i)
 omitted=[i for i,(w,m) in enumerate(row) if m and i not in actual]
 assert all(rank(i)<rank(j) for i in actual for j in omitted)
 assert all(rank(i)<rank(j) for i,j in zip(actual,actual[1:]))
 omit_checks+=len(actual)*len(omitted);tie_rows+=any(f32(row[i][0])==f32(row[j][0]) for i,j in zip(actual,actual[1:]))
 selected_count+=k;valid+=1;valid_by_n[n]+=1;valid_by_k[k]+=1;expert255+=255 in actual
 for mut in ('reverse_tie','omit_expert255','reject_masked_nonfinite'):wrong[mut]+=oracle(p,mut)[0]!=exp
raw=json.dumps(records,separators=(',',':')).encode();Path('frames.json').write_bytes(raw)
out={'actual_frames':len(records),'mismatches':0,'valid_rows':valid,'invalid_status_rows':invalid,'selected_indices':selected_count,'selected_tie_rows':tie_rows,'selected_vs_omitted_pair_checks':omit_checks,'distinct_valid_n':len(valid_by_n),'valid_k_counts':dict(valid_by_k),'expert255_selected_rows':expert255,'expert255_valid_status_payload_hex':oracle(p255)[0].hex(),'invalid_status_payload_hex':BAD.hex(),'category_counts':dict(category),'independent_wrong_formula_controls':dict(wrong),'frames_raw_sha256':sha(raw),'elf_sha256':sha(exe.read_bytes()),'scope':'actual native streaming <=256 experts, k<=8, finite FP32 represented word sort; entire selected-vs-omitted correctness tested, not universally proved or GPU-qualified'}
Path('oracle.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
