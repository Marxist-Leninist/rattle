"""One-source codeproof pipeline. Compile the theorem from exact executable
source, type-check MIR, build native verdict *from theorem*, then require
named mutated-source proof failures. No separate implementation is substituted.
This is a scoped proof receipt, not a proof of compiler or host runtime."""
import json,subprocess as S,os,hashlib,time
from pathlib import Path
import sys
root=Path(__file__).resolve().parent
j=json.loads((root/'suite.json').read_text());name=sys.argv[1];assert name in j
p=root/name
keys=['RATTLE','LOGIC_ROOT','CALL_TABLE','LOGIC_HASHES','CHECKED_LOGIC']
env={k:os.environ[k] for k in keys}
def h(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def run(stage,src,dest,extra=[]):
 args=[env['RATTLE'],stage,'--output',str(p/dest),'--threads','1','--crate-name','bench','--logic-hashes',env['LOGIC_HASHES'],'--checked-logic',env['CHECKED_LOGIC']]
 for line in (root/'logic.tsv').read_text().splitlines():
  k,v=line.split('\t');args+=['--logic',k+'='+ (env['CALL_TABLE'] if k=='RattleCallTable' else str(Path(env['LOGIC_ROOT'])/v))]
 t=time.monotonic()
 with (p/(dest+'.log')).open('wb') as f:r=S.run(args+extra+[str(p/src)],cwd=p,timeout=90,stdout=f,stderr=S.STDOUT)
 return {'stage':stage,'input':src,'input_sha256':h(p/src),'output':dest,'output_sha256':h(p/dest) if (p/dest).is_file() else None,'rc':r.returncode,'seconds':time.monotonic()-t}
proof=['--antt','Lib.antt='+str(p/'Lib.antt'),'--antt','Algebra.antt='+str(p/'Algebra.antt')]
rows=[]
for stage,src,dest,extra in [('theorem','main.rt','proof.theorem',proof),('typing','proof.theorem','proof.typing',[]),('verdict','proof.theorem','proof.elf',[])]:
 a=run(stage,src,dest,extra);rows.append(a);assert a['rc']==0,a
assert S.run([str(p/'proof.elf')],timeout=5).returncode==42
for src,goal in j[name]['negative'].items():
 dest=src+'.negative.theorem';a=run('theorem',src,dest,proof);rows.append(a)
 log=(p/(dest+'.log')).read_text()
 named=j[name].get('negative_named_obligation',{}).get(src)
 assert a['rc']==1 and goal in log and ('goal does not follow' in log or (named is not None and named in log and 'has goals that its tactic' in log)),a
result={'module':name,'scope':j[name]['scope'],'compiler_sha256':h(env['RATTLE']),'source_sha256':h(p/'main.rt'),'native_exit':42,'stages':rows,'all_controls_passed':True,'whole_compiler_or_runtime_proved':False}
(p/'fresh-codeproof-receipt.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
