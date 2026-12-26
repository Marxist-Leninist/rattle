#!/usr/bin/env python3
"""One-field-at-a-time observed control panel, fresh native process for every frame."""
import hashlib,json,struct,subprocess,pathlib
from external_oracle import pack,model,MAX,ELF
P=pathlib.Path(__file__).resolve().parent
plans=[('interval',0,[10,12,14,16],{0:13,1:14,2:12,3:13}),('budget_tokens',1,[1,10,10,0,0,10],{0:2,1:11,2:11,3:MAX,4:MAX,5:11}),('budget_gpu',1,[2,0,0,10,10,10],{0:1,1:MAX,2:MAX,3:11,4:11,5:11}),('tokens_per_parameter',2,[100,100,1000],{0:99,1:101,2:1001}),('readiness',3,[10]*10,{i:(9 if i<5 else 11) for i in range(10)}),('reversal',4,[1,2],{0:0,1:1}),('eligibility',5,[1]*6+[2],{**{i:0 for i in range(6)},6:1})]
assert hashlib.sha256(ELF.read_bytes()).hexdigest()=='c162667702c9efa2e5b412be843fdeff921992f1369a621190a0333631c0a5ac'
rows=[]
def run(packet):
 out=subprocess.run([str(ELF)],input=packet,capture_output=True,timeout=2)
 assert out.returncode==0 and len(out.stdout)==8 and not out.stderr
 v=struct.unpack('<Q',out.stdout)[0];assert v==model(packet)
 return v
for name,op,base,changes in plans:
 base=base+[0]*(10-len(base));v=run(pack(op,*base));rows.append(dict(panel=name,kind='baseline',args=base,output=v))
 for i in range(10):
  alt=base[:];alt[i]=changes.get(i,MAX);v2=run(pack(op,*alt));rows.append(dict(panel=name,kind='one_field',index=i,old=base[i],new=alt[i],expected=model(pack(op,*alt)),observed=v2,changed=v2!=v))
 # Expected active vs intentionally ignored coordinates, incl budget's inactive axis.
 observed=[row['index'] for row in rows if row['panel']==name and row['kind']=='one_field' and row['changed']]
 expected= [0,1,2,5] if name=='budget_tokens' else [0,3,4,5] if name=='budget_gpu' else list(changes)
 assert observed==expected,(name,observed,expected)
print(json.dumps(dict(artifact_sha256=hashlib.sha256(ELF.read_bytes()).hexdigest(),fresh_process_cases=len(rows),changed_one_field=sum(x.get('changed',False) for x in rows),unchanged_one_field=sum(x.get('kind')=='one_field' and not x.get('changed',False) for x in rows),mismatches=0,rows=rows,scope='separate process per fixture; persistent state/repeated-call behavior untested'),indent=2))
