# SPDX-License-Identifier: Apache-2.0
#!/usr/bin/env python3
import argparse,hashlib,importlib.util,json,resource,shutil,subprocess,sys,time
from pathlib import Path
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent
p=argparse.ArgumentParser(description='One semantic RF negative control; preserves and restores the owned baseline cache.')
p.add_argument('--positive-receipt',type=Path,required=True)
p.add_argument('--positive-receipt-sha256',required=True)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--input-helper',type=Path,default=ROOT.parent.parent/'rattle_lifecycle/verify.py')
a=p.parse_args();BASE=a.positive_receipt
initial=json.loads(BASE.read_text());cache=Path(initial['command'][initial['command'].index('--output')+1])
work=a.output.resolve();work.mkdir(parents=True,exist_ok=False)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def require(x,why):
 if not x:raise RuntimeError(why)
def files(p):return {str(f.relative_to(p)):sha(f) for f in p.rglob('*') if f.is_file()}
r={'status':'preflight','scope':'semantic_negative_control','mutant':'post-fetch preparation claims RF=true instead of actual RF=false','whole_native_verdict':False,'added_axioms':[]}
def save():(work/'receipt.json').write_text(json.dumps(r,indent=2)+'\n')
save()
try:
 require(sha(BASE)==a.positive_receipt_sha256,'Positive receipt hash differs')
 base=json.loads(BASE.read_text());require(base['status']=='passed' and base['returncode']==0 and base.get('input_observations_unchanged') is True,'Baseline not accepted with unchanged inputs')
 require(base.get('added_axioms')==[],'Baseline adds axioms or omits axiom evidence')
 helper=a.input_helper;require(sha(helper)==base['input_helper_sha256'],'Helper differs')
 spec=importlib.util.spec_from_file_location('bound_inputs',helper);h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h)
 base_command=list(base['command'])
 base_manifest=Path(base_command[base_command.index('--logic-hashes')+1])
 require(sha(Path(base_command[0]))==base['compiler_sha256'],'Baseline compiler differs')
 require(sha(base_manifest)==base['logic_hashes_sha256'],'Baseline logic manifest differs')
 require(h.logic_inputs(base_command,base_manifest)==base['logic_sources'],'Baseline logic sources differ')
 require(h.tree_fingerprint(cache)==base['checked_logic_output'],'Baseline cache changed')
 source_root=next(Path(base['command'][i+1].split('=',1)[1]) for i,x in enumerate(base['command']) if x=='--logic' and base['command'][i+1].startswith('FetchedExecution='))
 original=source_root/'Lib.antt';s=original.read_text()
 mutant=(ROOT/'rf_negative.antt').read_text()
 require(sum(line.startswith('pub ') for line in mutant.splitlines())==1 and 'pub rf_preserved_true :' in mutant,'Not the single named mutant')
 r['declaration']='FetchedExecutionNegativeV2.rf_preserved_true'
 r['declaration_count']=1
 lemma=work/'lemma';lemma.mkdir();(lemma/'Lib.antt').write_text(mutant)
 before=files(cache);metadata=['begun','libraries','carried/sum'];snapshot=work/'baseline-metadata'
 for name in metadata:
  p=snapshot/name;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(cache/name,p)
 shutil.copy2(BASE,work/'baseline-receipt.json');shutil.copy2(cache/'FetchedExecution.oantt',work/'baseline-FetchedExecution.oantt');shutil.copy2(original,work/'baseline-Lib.antt')
 (work/'baseline-cache-file-hashes.json').write_text(json.dumps(before,sort_keys=True)+'\n')
 command=list(base['command']);manifest=work/'logic.hashes';manifest.write_bytes(Path(command[command.index('--logic-hashes')+1]).read_bytes())
 raw=(lemma/'Lib.antt').read_bytes()+b'\0'
 with manifest.open('a') as f:print('FetchedExecutionNegativeV2',hashlib.sha256(len(raw).to_bytes(8,'little')+raw).hexdigest(),'Lib.antt',file=f)
 command[command.index('--logic-hashes')+1]=str(manifest);command+=['--logic','FetchedExecutionNegativeV2='+str(lemma)]
 inputs=h.logic_inputs(command,manifest);runner_sha=sha(Path(__file__))
 require(shutil.disk_usage(ROOT).free>=512*1024**2,'Disk floor512MiB')
 r.update(status='running',command=command,baseline_receipt_sha256=sha(BASE),baseline_interface_sha256=sha(cache/'FetchedExecution.oantt'),baseline_cache=base['checked_logic_output'],runner_sha256=runner_sha,compiler_sha256=sha(Path(command[0])),logic_sources=inputs,logic_hashes_sha256=sha(manifest),mutant_source_sha256=sha(lemma/'Lib.antt'),baseline_source_sha256=sha(original))
 save();start=time.monotonic()
 with (work/'check.log').open('w') as log:
  try:result=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,timeout=240);rc=result.returncode
  except subprocess.TimeoutExpired:rc='timeout'
 r.update(returncode=rc,seconds=time.monotonic()-start,child_peak_rss_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
 require(h.logic_inputs(command,manifest)==inputs,'Proof source changed')
 require(sha(Path(__file__))==runner_sha,'Runner changed')
 require(sha(Path(command[0]))==r['compiler_sha256'],'Compiler changed')
 require(sha(BASE)==a.positive_receipt_sha256,'Positive receipt changed')
 require(sha(helper)==base['input_helper_sha256'],'Input helper changed')
 require(sha(base_manifest)==base['logic_hashes_sha256'],'Baseline logic manifest changed')
 require(h.logic_inputs(base_command,base_manifest)==base['logic_sources'],'Baseline logic sources changed')
 after=files(cache);changed=[p for p in before if after.get(p)!=before[p]];new=sorted(set(after)-set(before))
 require(set(changed)<=set(metadata),'Imported cached proof changed: '+str(changed))
 require(all(p in ['FetchedExecutionNegativeV2.oantt','carried/FetchedExecutionNegativeV2.rests'] for p in new),'Unexpected new cache file: '+str(new))
 preserved=work/'rejected-cache'
 for name in new:
  dest=preserved/name;dest.parent.mkdir(parents=True,exist_ok=True);(cache/name).replace(dest)
 for name in metadata:shutil.copy2(snapshot/name,cache/name)
 require(h.tree_fingerprint(cache)==base['checked_logic_output'],'Baseline cache restore differs')
 r.update(input_observations_unchanged=True,baseline_cache_restored=True,baseline_interface_unchanged=sha(cache/'FetchedExecution.oantt')==(base['lemma_interface_sha256'] if 'lemma_interface_sha256' in base else base['interfaces']['FetchedExecution']),cache_changed_metadata=changed,rejected_cache_files=new,check_log_sha256=sha(work/'check.log'))
 log=(work/'check.log').read_text()
 require(rc==1,'Expected a proof rejection, got '+str(rc))
 require('FetchedExecutionNegativeV2' in log,'Wrong library rejected')
 require(r['declaration_count']==1 and 'pub rf_preserved_true :' in mutant,'Named mutant attribution failed')
 require('true` (expected)' in log and 'false` (found)' in log,'Expected RF truth-value contradiction missing')
 require('Scope' not in log and 'Parse' not in log and 'ResourceLimit' not in log,'Non-semantic failure')
 r.update(status='rejected_as_expected',semantic_rejection=True);save();print(json.dumps({'status':r['status'],'receipt':str(work/'receipt.json'),'seconds':r['seconds']}))
except BaseException as e:
 r.update(status='failed',error=type(e).__name__+': '+str(e));save();raise
