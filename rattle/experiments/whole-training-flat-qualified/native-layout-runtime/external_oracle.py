#!/usr/bin/env python3
"""Independent external Python arbitrary-precision input/output oracle; never calls a fallback."""
import hashlib, itertools, json, pathlib, random, struct, subprocess, sys
P=pathlib.Path(__file__).resolve().parent
ELF=P/'flat_runtime.elf'
MAX=(1<<64)-1
U32=(1<<32)-1

def expect(packet):
 if len(packet)<21:return MAX
 mode,b,t,d,T,W=struct.unpack('>BIIIII',packet[:21])
 if mode not in (0,1) or b>=65536 or T>=65536 or t>=T:return MAX
 row=b*T+t
 assert divmod(row,T)==(b,t)
 if mode==0:return row
 if W>=65536 or d>=W:return MAX
 out=row*W+d
 assert divmod(out,W)==(row,d)
 assert divmod(out//W,T)==(b,t)
 assert out<1<<48
 return out

def pack(mode,b,t,d,T,W):return struct.pack('>BIIIII',mode,b,t,d,T,W)

def corpus():
 r=random.Random(20261226); rows=[]
 for mode in (0,1):
  for b,T,W in itertools.product((0,1,65534,65535),(1,2,65535),(1,2,65535)):
   for t,d in {(0,0),(T-1,W-1)}:rows.append(('boundary',pack(mode,b,t,d,T,W)))
  for _ in range(384):
   T=r.randint(1,65535);W=r.randint(1,65535)
   rows.append(('random_valid',pack(mode,r.randrange(65536),r.randrange(T),r.randrange(W),T,W)))
  for _ in range(192):
   T=r.randint(1,65535);W=r.randint(1,65535);a=[r.randrange(65536),r.randrange(T),r.randrange(W),T,W]
   which=r.choice((0,1,3) if mode==0 else (0,1,2,3,4))
   a[which]=r.choice((65536,U32)) if which in (0,3,4) else r.choice((T if which==1 else W,U32))
   rows.append(('random_invalid',pack(mode,*a)))
  for idx in range(5):
   a=[0,0,0,1,1];a[idx]=0 if idx in (3,4) else U32
   rows.append(('explicit_invalid_or_ignored',pack(mode,*a)))
 for mode in (2,7,255):rows.append(('bad_mode',pack(mode,1,0,0,1,1)))
 for mode in (0,1):
  full=pack(mode,7,63,255,64,256)
  for n in range(len(full)):rows.append(('truncated',full[:n]))
  rows.append(('trailing_ignored',full+b'\xff\x01'))
 return rows

def main():
 want_sha=hashlib.sha256(ELF.read_bytes()).hexdigest()
 assert want_sha=='4099a8cb56a6edde3d7478a1f927e56f9b1d2b7d86e6ab9ade662fe4f92e9c18'
 categories={};observed=[];inputs=[];seen=set();negative_wrong=0
 for cat,p in corpus():
  want=expect(p);run=subprocess.run([str(ELF)],input=p,capture_output=True,timeout=2)
  assert run.returncode==0 and len(run.stdout)==8 and not run.stderr,(cat,p.hex(),run.returncode,run.stderr)
  got=struct.unpack('<Q',run.stdout)[0]
  assert got==want,(cat,p.hex(),got,want)
  categories[cat]=categories.get(cat,0)+1;seen.add(got)
  inputs.append(dict(category=cat,input_hex=p.hex()));observed.append(dict(output_hex=run.stdout.hex(),rc=run.returncode))
  if want!=MAX:
   negative_wrong+=int((want+1)&MAX!=got)
 assert len(seen)>500 and negative_wrong>500
 def write(name,value):
  b=(json.dumps(value,sort_keys=True,separators=(',',':'))+'\n').encode();(P/name).write_bytes(b);return hashlib.sha256(b).hexdigest()
 ins=write('input-manifest.json',inputs);outs=write('observed-outputs.json',observed)
 result=dict(artifact_sha256=want_sha,cases=len(inputs),category_counts=categories,unique_output_values=len(seen),mismatches=0,stdout_bytes=8*len(inputs),wrong_plus_one_control_mismatches=negative_wrong,input_manifest_sha256=ins,observed_output_manifest_sha256=outs,oracle_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest() if False else hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),scope='actual native executable external synthetic bytes/result words, not BLAS, training, or stdio/backend theorem')
 print(json.dumps(result,indent=2))
if __name__=='__main__':main()
