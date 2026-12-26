# SPDX-License-Identifier: Apache-2.0
"""Post-run roundtrip and deliberate tamper controls; no training rerun."""
import copy,hashlib,json,shutil,tempfile
from pathlib import Path
import numpy as np
from collector import aggregate,canonical,sha,checked_plan
P='2a3f0d64767cd8ce0dd54c85a0bcda7b5db0c36fa61f19f7f295b8984839bec2'
M='22ecd9c9595dec48ab454d66475c1b93db46954ed09eebf936591ff82ed83171'
O='fe8e26a933986e3a817dfbeb2554188af0d23097b6a15aa5dba0a3c672a146f2'
root=Path('.').resolve();p=checked_plan(root/'PLAN.json',P)
obs=aggregate(root/'PLAN.json',P,root/'runs',root/'RUN-MANIFEST.json',M)
assert sha(canonical(obs))==O==sha((root/'OBSERVED.json').read_bytes())
# Reproduce only the deterministic target index schedule, not training or prediction.
schedule_checks=0
for a,rs in obs['run_receipts'].items():
 for r in rs:
  rng=np.random.Generator(np.random.PCG64(r['seed']+100000));allidx=[]
  for _ in range(p['steps_per_seed']):allidx.append(rng.integers(0,p['dataset']['train']['target_count'],size=p['batch_targets'],dtype=np.int64).astype('<u4'))
  joined=np.concatenate(allidx)
  assert len(joined)==r['tokens'] and len(np.unique(joined))==r['train_unique_target_positions'] and sha(joined.tobytes())==r['batch_schedule_sha256'];schedule_checks+=1
tests=[]
def rewrite(pt,obj):pt.chmod(0o600);pt.write_bytes(canonical(obj))
def prepare(d):
 for f in ['PLAN.json','RUN-MANIFEST.json',*p['source_files']]:shutil.copyfile(root/f,d/f)
 shutil.copytree(root/'runs',d/'runs')
def check(label,alter,expected):
 with tempfile.TemporaryDirectory(prefix='receipt-negative-',dir=root) as tmp:
  d=Path(tmp);prepare(d);expected_m=alter(d) or M
  try:aggregate(d/'PLAN.json',P,d/'runs',d/'RUN-MANIFEST.json',expected_m)
  except (ValueError,KeyError,FileNotFoundError) as e:
   assert expected in str(e),(label,str(e),expected)
   tests.append({'name':label,'rejected':True,'expected':expected,'observed':str(e).split('/')[-1] if isinstance(e,FileNotFoundError) else str(e)})
  else:raise AssertionError('accepted '+label)
def plan_tamper(d):
 z=json.loads((d/'PLAN.json').read_bytes());z['gate_plan']['min_tokens']=0;rewrite(d/'PLAN.json',z)
def source_tamper(d):x=d/'collector.py';x.write_bytes(x.read_bytes()+b'\n# altered\n')
def missing(d):(d/'runs'/'fast_sgd-6201.json').unlink()
def alter_receipt(d):x=d/'runs'/'fast_sgd-6201.json';x.chmod(0o600);x.write_bytes(x.read_bytes()+b' ')
def alter_manifest(d):
 alter_receipt(d);m=json.loads((d/'RUN-MANIFEST.json').read_bytes());m['files']['fast_sgd-6201.json']=sha((d/'runs'/'fast_sgd-6201.json').read_bytes());rewrite(d/'RUN-MANIFEST.json',m)
def semantic(key,val):
 def f(d):
  x=d/'runs'/'fast_sgd-6201.json';r=json.loads(x.read_bytes());r[key]=val;rewrite(x,r)
  m=json.loads((d/'RUN-MANIFEST.json').read_bytes());m['files'][x.name]=sha(x.read_bytes());rewrite(d/'RUN-MANIFEST.json',m)
  # hypothetical re-reviewed altered manifest only tests semantic validation;
  # real published M remains unchanged and would reject this manifest.
  return sha((d/'RUN-MANIFEST.json').read_bytes())
 return f
check('altered_plan',plan_tamper,'plan_digest_mismatch')
check('altered_source',source_tamper,'source_digest_mismatch')
check('missing_receipt',missing,'No such file')
check('altered_receipt_bytes',alter_receipt,'receipt_file_digest_mismatch')
check('self_rehashed_manifest_without_external_pin',alter_manifest,'receipt_manifest_digest_mismatch')
for k,v,reason in [('tokens',16383,'receipt_budget_mismatch'),('gpu_ticks',1,'receipt_budget_mismatch'),('warmup_steps_completed',0,'receipt_budget_mismatch'),('seed',999,'receipt_identity_mismatch:seed'),('config_digest','0'*64,'receipt_identity_mismatch:config_digest'),('continuation_id','0'*64,'receipt_identity_mismatch:continuation_id'),('source_manifest','0'*64,'receipt_identity_mismatch:source_manifest'),('dev_bpb',8.0,'predeclared_dev_floor_failed'),('curve',[],'learning_curve_missing'),('step_completion_clock',[],'step_clock_counter_or_time'),('first_observed_target_hits',{},'first_observed_target_hit_mismatch'),('targets_completed_by_train_only_deadline',0,'deadline_count_mismatch'),('test_used_for_selection',True,'test_selection'),('initial_weight_sha256',obs['run_receipts']['fast_sgd'][0]['final_weight_sha256'],'weights_unchanged'),('batch_schedule_sha256','0'*64,'matched_seed_or_batch_schedule_mismatch')]:
 check('semantic_'+k,semantic(k,v),reason)
out={'roundtrip_exact':True,'verified_observed_sha256':O,'pinned_plan_sha256':P,'pinned_manifest_sha256':M,'independent_schedule_checks':schedule_checks,'tamper_controls':tests,'all_rejected':all(x['rejected'] for x in tests),'scope':'hash integrity against separately pinned manifest plus semantic constraints, not authenticity attestation; actual train not rerun'}
Path('COLLECTOR-CONTROLS.json').write_bytes(canonical(out));print('controls',len(tests),'schedule',schedule_checks,'roundtrip exact')
