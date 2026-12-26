#!/usr/bin/env python3
"""Independent Python numeric policy, full u64 external input packets, no native fallback."""
import hashlib,itertools,json,pathlib,random,struct,subprocess
P=pathlib.Path(__file__).resolve().parent;ELF=P/'evidence_runtime.elf';MAX=(1<<64)-1
I=10**12;TOK=10**15;PAR=10**12;MM=10**6

def model(packet):
 if len(packet)<81:return MAX
 op,*x=struct.unpack('>B10Q',packet[:81])
 if op==0:
  al,ah,bl,bh=x[:4]
  if al>ah or bl>bh or max(ah,bh)>I:return MAX
  if max(al,bl)<=min(ah,bh):return 0
  return 1 if al<bl else 2
 if op==1:
  axis,at,bt,ag,bg,target=x[:6]
  if axis not in (1,2):return MAX
  vals=(at,bt) if axis==1 else (ag,bg)
  return int(set(vals)=={target})
 if op==2:
  t,p,m=x[:3]
  if t>TOK or not 1<=p<=PAR or m>MM:return MAX
  # Independent quotient/rational inequality: ceil(p*m/1000)<=t.
  return int((p*m+999)//1000<=t)
 if op==3:return int(all(observed-required>=0 for observed,required in zip(x[:5],x[5:])))
 if op==4:
  earlier,later=x[:2]
  return int({earlier,later}=={1,2}) if max(earlier,later)<=2 else MAX
 if op==5:
  flags=x[:6];order=x[6]
  if any(v not in (0,1) for v in flags) or order not in (0,1,2):return MAX
  return order if sum(flags)==6 else 0
 return MAX

def pack(op,*x):return struct.pack('>B10Q',op,*(list(x)+[0]*(10-len(x))))

def corpus():
 r=random.Random(20261226);rows=[]
 def add(kind,op,*x):rows.append((kind,pack(op,*x)))
 # Strict interval comparisons, ties, max-bound and malformed ranges.
 for al,ah,bl,bh in [(0,0,0,0),(0,0,1,1),(1,1,0,0),(0,1,1,2),(I,I,I,I),(I-1,I-1,I,I),(I,I,I-1,I-1),(I,I-1,0,0),(0,I+1,0,0),(MAX,MAX,0,0)]:add('boundary',0,al,ah,bl,bh)
 for k in range(192):
  al,ah=sorted((r.randrange(I+1),r.randrange(I+1)));bl,bh=sorted((r.randrange(I+1),r.randrange(I+1)))
  if k%4==0:ah=al-1 if al else I+1
  add('random_invalid' if k%4==0 else 'random_valid',0,al,ah,bl,bh)
 # Both budget axes, exact equality and extreme u64 values.
 for axis,target in itertools.product((0,1,2,3,MAX),(0,MAX,10**15)):
  add('boundary',1,axis,target,target,target,target,target)
  add('boundary',1,axis,0,MAX,MAX,0,target)
 for k in range(192):
  axis=(1,2,0)[k%3];target=r.getrandbits(64);x=[r.getrandbits(64) for _ in range(4)]
  if axis in (1,2) and k%2:x[2*(axis-1):2*axis]=[target,target]
  add('random_invalid' if axis==0 else 'random_valid',1,axis,*x,target)
 # Tokens/parameter exact ceil threshold and invalid overflow/domain inputs.
 for t,p,m in [(0,1,0),(0,1,1),(1,1,1),(TOK,PAR,MM),(TOK-1,PAR,MM),(TOK+1,PAR,MM),(0,0,0),(0,PAR+1,1),(0,1,MM+1),(MAX,MAX,MAX)]:add('boundary',2,t,p,m)
 for k in range(192):
  p=r.randint(1,PAR);m=r.randint(0,MM);c=(p*m+999)//1000;t=max(0,c+(k%3-1))
  if k%5==0:p=0
  add('random_invalid' if k%5==0 else 'random_valid',2,t,p,m)
 # Readiness admits the complete u64 domain: equality, one deficient coordinate, extremes.
 for v in (0,1,MAX):
  add('boundary',3,*([v]*10));add('boundary',3,*([0]*5+[v]*5))
 for k in range(192):
  req=[r.getrandbits(64) for _ in range(5)];obs=req[:]
  if k%2:idx=k%5;obs[idx]=max(0,req[idx]-1)
  if k%7==0:obs=[r.getrandbits(64) for _ in range(5)]
  add('random_valid',3,*obs,*req)
 for a,b in itertools.product((0,1,2,3,MAX),repeat=2):add('boundary',4,a,b)
 for flags in itertools.product((0,1),repeat=6):
  for order in (0,1,2):add('exhaustive_eligible',5,*flags,order)
 for idx in range(7):
  for v in (3,MAX):
   x=[1]*6+[2];x[idx]=v;add('invalid_flags_order',5,*x)
 for op in (6,255):add('bad_mode',op,*([MAX]*10))
 # Every short prefix for each operation; trailing bytes deliberately ignored.
 for op in range(6):
  x=pack(op,*([1]*10))
  for n in range(81):rows.append(('truncated',x[:n]))
  rows.append(('trailing_ignored',x+b'\x00\xff'))
 return rows

def main():
 a=hashlib.sha256(ELF.read_bytes()).hexdigest();assert a=='c162667702c9efa2e5b412be843fdeff921992f1369a621190a0333631c0a5ac'
 ins=[];outs=[];categories={};opcounts={};valcounts={};seen=set();wrong=0
 for cat,p in corpus():
  expected=model(p);r=subprocess.run([str(ELF)],input=p,capture_output=True,timeout=2)
  assert r.returncode==0 and len(r.stdout)==8 and not r.stderr,(cat,p.hex(),r.returncode,r.stderr)
  got=struct.unpack('<Q',r.stdout)[0];assert got==expected,(cat,p.hex(),got,expected)
  categories[cat]=categories.get(cat,0)+1
  op=str(p[0]) if p else 'empty';opcounts[op]=opcounts.get(op,0)+1
  valcounts[str(got)]=valcounts.get(str(got),0)+1
  seen.add(got);wrong+=int(expected!=MAX and ((expected+1)&MAX)!=got)
  ins.append(dict(category=cat,input_hex=p.hex()));outs.append(dict(rc=r.returncode,output_hex=r.stdout.hex()))
 assert seen=={0,1,2,MAX} and wrong>500
 def write(name,data):
  b=(json.dumps(data,sort_keys=True,separators=(',',':'))+'\n').encode();(P/name).write_bytes(b);return hashlib.sha256(b).hexdigest()
 i=write('input-manifest.json',ins);o=write('observed-outputs.json',outs)
 print(json.dumps(dict(artifact_sha256=a,cases=len(ins),category_counts=categories,operation_counts=opcounts,observed_result_counts=valcounts,mismatches=0,stdout_bytes=len(outs)*8,wrong_plus_one_control_mismatches=wrong,input_manifest_sha256=i,observed_output_manifest_sha256=o,oracle_source_sha256=hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),scope='actual external native numeric dispatch, not authentic study identity or causal evidence validation'),indent=2))
if __name__=='__main__':main()
