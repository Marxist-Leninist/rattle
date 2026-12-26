#!/usr/bin/env python3
"""Independent rational serial-time projection, actual native input/output only."""
from fractions import Fraction
import hashlib,json,pathlib,random,struct,subprocess
P=pathlib.Path(__file__).resolve().parent;ELF=P/'step_runtime.elf';MAX=(1<<64)-1;CAP=10**10;TARGET=Fraction(11,10)

def model(packet):
 if len(packet)<17:return MAX
 mode,step,saved=struct.unpack('>BQQ',packet[:17])
 if mode not in (0,1) or not 1<=step<=CAP or saved>step:return MAX
 projected=step-saved
 if mode==0:return projected
 # The closed inequality includes zero projected time, where a ratio is undefined.
 # For positive projection compare exact fractions instead of the implementation's saved*11 test.
 return 1 if projected==0 else int(Fraction(step,projected)>=TARGET)

def pack(mode,step,saved):return struct.pack('>BQQ',mode,step,saved)

def corpus():
 rng=random.Random(20261226);rows=[]
 for op in (0,1):
  for step in (1,2,10,11,12,110,111,1000,4554746003,CAP-1,CAP):
   k=(step+10)//11
   for saved in sorted({0,step,k,max(0,k-1),min(step,k+1)}):rows.append(('boundary',pack(op,step,saved)))
  for _ in range(256):
   step=rng.randint(1,CAP);k=(step+10)//11
   for delta in (-1,0,1):rows.append(('random_threshold',pack(op,step,min(step,max(0,k+delta)))))
  for _ in range(128):
   step=rng.randint(1,CAP);saved=rng.randint(0,step);rows.append(('random_valid',pack(op,step,saved)))
  for k in range(96):
   step=rng.randint(1,CAP)
   if k%3==0:step=0;saved=rng.choice((0,1,MAX))
   elif k%3==1:step=rng.choice((CAP+1,MAX));saved=rng.choice((0,1,MAX))
   else:saved=rng.choice((step+1,MAX))
   rows.append(('random_invalid',pack(op,step,saved)))
  for step,saved in [(0,0),(0,MAX),(CAP+1,0),(MAX,0),(CAP,CAP+1),(1,MAX),(MAX,MAX)]:rows.append(('overflow_invalid',pack(op,step,saved)))
  q=pack(op,110,10)
  for n in range(17):rows.append(('truncated',q[:n]))
  rows.append(('trailing_ignored',q+b'\xaa\xbb'))
 for op in (2,255):rows.append(('bad_mode',pack(op,110,10)))
 # One explicit row for each numeric change plus recorded base, separate fresh process.
 for op in (0,1):
  for step,saved in [(110,10),(111,10),(110,9),(110,11),(0,10),(110,111)]:rows.append(('field_panel',pack(op,step,saved)))
 return rows

def main():
 a=hashlib.sha256(ELF.read_bytes()).hexdigest();assert a=='3f0e448a272963e903f4a7f7774105647fff8ede9aca4fff8c0da7a88ae1bdef'
 ins=[];outs=[];cats={};ops={};panel=[];unique=set();wrong={'strict':0,'12_saved':0,'new_time_plus1':0};zero_proj=0
 for cat,p in corpus():
  expected=model(p);r=subprocess.run([str(ELF)],input=p,capture_output=True,timeout=2)
  assert r.returncode==0 and len(r.stdout)==8 and not r.stderr,(p.hex(),r.returncode,r.stderr)
  got=struct.unpack('<Q',r.stdout)[0];assert got==expected,(p.hex(),got,expected)
  cats[cat]=cats.get(cat,0)+1;op=str(p[0]) if p else 'empty';ops[op]=ops.get(op,0)+1;unique.add(got)
  if expected!=MAX and len(p)>=17:
   mode,step,saved=struct.unpack('>BQQ',p[:17]);zero_proj+=int(step==saved)
   if mode==0:wrong['new_time_plus1']+=int(step-saved+1!=got)
   if mode==1:wrong['strict']+=int(int(11*saved>step)!=got);wrong['12_saved']+=int(int(12*saved>=step)!=got)
  if cat=='field_panel':panel.append(dict(input_hex=p.hex(),output=got))
  ins.append(dict(category=cat,input_hex=p.hex()));outs.append(dict(rc=r.returncode,output_hex=r.stdout.hex()))
 assert all(v>0 for v in wrong.values()) and len(unique)>500
 def write(name,data):
  b=(json.dumps(data,sort_keys=True,separators=(',',':'))+'\n').encode();(P/name).write_bytes(b);return hashlib.sha256(b).hexdigest()
 i=write('input-manifest.json',ins);o=write('observed-outputs.json',outs);f=write('field-panel.json',panel)
 print(json.dumps(dict(artifact_sha256=a,cases=len(ins),category_counts=cats,operation_counts=ops,distinct_results=len(unique),mismatches=0,stdout_bytes=len(outs)*8,wrong_formula_control_mismatches=wrong,zero_projected_time_cases=zero_proj,input_manifest_sha256=i,observed_output_manifest_sha256=o,field_panel_sha256=f,oracle_source_sha256=hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),scope='actual external integer serial-cost projection; no measured speed, throughput division by zero, actual trainer, or persistent-state claim'),indent=2))
if __name__=='__main__':main()
