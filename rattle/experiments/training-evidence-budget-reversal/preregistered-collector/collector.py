# SPDX-License-Identifier: Apache-2.0
"""Evidence receipts for exact target-token budgets; no inferred GPU time.
Hash-bound plan and externally pinned receipt manifest detect altered bytes.
Hash integrity is not authentication of the recorder or hardware."""
import hashlib,json,os,math,time
from pathlib import Path
from decimal import Decimal, ROUND_FLOOR, ROUND_CEILING
from datetime import datetime, timezone
def canonical(x):return (json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
def sha(b):return hashlib.sha256(b).hexdigest()
def digest(x):return sha(canonical(x))
def read_json(p):return json.loads(Path(p).read_bytes())
def write_once(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('xb') as f:
  f.write(canonical(x));f.flush();os.fsync(f.fileno())
 p.chmod(0o444)
 return sha(p.read_bytes())
def checked_plan(path,expected_sha):
 raw=Path(path).read_bytes()
 if sha(raw)!=expected_sha:raise ValueError('plan_digest_mismatch')
 p=json.loads(raw)
 if p['schema']!='training-evidence-plan-v1' or p['budget_axis']!='tokens' or p['device']['gpu_ticks_basis']!='no_gpu_used_cpu_only':raise ValueError('unsupported_budget_or_device')
 if len(set(p['seeds']))!=len(p['seeds']) or len(p['seeds'])<p['gate_plan']['min_seeds']:raise ValueError('cohort_invalid')
 if p['target_tokens_per_seed']!=p['batch_targets']*p['steps_per_seed'] or p['target_tokens_per_seed']!=p['gate_plan']['target']:raise ValueError('plan_budget_inconsistent')
 if not (0<=p['warmup_steps']<=p['steps_per_seed']):raise ValueError('warmup_invalid')
 if p['gate_plan']['axis']!='tokens' or p['gate_plan']['min_gpu_ticks']!=0:raise ValueError('plan_axis_or_gpu_floor')
 if p['gate_plan']['min_tokens']>p['target_tokens_per_seed']:raise ValueError('plan_floor_inconsistent')
 for name,h in p['source_files'].items():
  if sha((Path(path).parent/name).read_bytes())!=h:raise ValueError('source_digest_mismatch:'+name)
 return p
def envelope(lo,hi):
 return [int((Decimal(str(lo))*1000000).to_integral_value(rounding=ROUND_FLOOR)),int((Decimal(str(hi))*1000000).to_integral_value(rounding=ROUND_CEILING))]
def loss_valid(x):return isinstance(x,(float,int)) and not isinstance(x,bool) and math.isfinite(x) and x>=0
def receipt_payload(p,plan_sha,arm,seed,run):
 cfg=p['arms'][arm]
 return {'schema':'training-evidence-run-v1','plan_sha256':plan_sha,'arm_id':arm,'seed':seed,'config_digest':digest(cfg),'cohort_digest':digest(p['seeds']),'continuation_id':digest({'plan_sha256':plan_sha,'arm_id':arm,'seed':seed,'config_digest':digest(cfg)}),'dataset':p['dataset'],'metric':p['metric'],'source_manifest':digest(p['source_files']),'device':p['device'],**run}
def validate_run(r,p,plan_sha,arm,seed):
 need=receipt_payload(p,plan_sha,arm,seed,{})
 for k,v in need.items():
  if r.get(k)!=v:raise ValueError('receipt_identity_mismatch:'+k)
 if r['tokens']!=p['target_tokens_per_seed'] or r['steps']!=p['steps_per_seed'] or r['warmup_steps_completed']!=p['warmup_steps'] or r['gpu_ticks']!=0:raise ValueError('receipt_budget_mismatch')
 if r['parameters']!=p['parameters'] or r['test_targets']!=p['dataset']['test']['target_count'] or r['dev_targets']!=p['dataset']['dev']['target_count']:raise ValueError('receipt_parameters_or_eval_targets')
 if r['train_unique_target_positions']<1 or r['train_unique_target_positions']>min(r['tokens'],p['dataset']['train']['target_count']):raise ValueError('unique_target_count')
 if not all(loss_valid(r[k]) for k in ['dev_bpb','test_bpb','train_last_batch_bpb']):raise ValueError('not_finite_loss')
 if r['dev_bpb']>p['max_final_dev_bpb_per_seed']:raise ValueError('predeclared_dev_floor_failed')
 if len(r['curve'])!=len(p['dev_probe_steps']) or [x['step'] for x in r['curve']]!=p['dev_probe_steps']:raise ValueError('learning_curve_missing')
 for x in r['curve']:
  if x['targets']!=x['step']*p['batch_targets'] or not loss_valid(x['dev_bpb']):raise ValueError('curve_counter_or_loss')
  if x['checkpoint_step']!=x['step'] or x['checkpoint_age_steps']!=0 or not loss_valid(x['checkpoint_age_seconds_at_evaluation_completion']) or not loss_valid(x['train_only_seconds']) or not loss_valid(x['inclusive_seconds']) or x['inclusive_seconds']<x['train_only_seconds']:raise ValueError('curve_clock_or_checkpoint_age')
  if len(x['checkpoint_weight_sha256'])!=64:raise ValueError('curve_checkpoint_identity')
 if any(x['train_only_seconds']>y['train_only_seconds'] or x['inclusive_seconds']>y['inclusive_seconds'] for x,y in zip(r['curve'],r['curve'][1:])):raise ValueError('curve_clock_nonmonotone')
 hits={str(v):next((x for x in r['curve'] if x['dev_bpb']<=v),None) for v in p['target_ladder_dev_bpb']}
 if r['first_observed_target_hits']!=hits:raise ValueError('first_observed_target_hit_mismatch')
 sc=r['step_completion_clock']
 if len(sc)!=r['steps'] or any(x['targets']!=(i+1)*p['batch_targets'] or not loss_valid(x['train_only_seconds']) or not loss_valid(x['inclusive_seconds']) or x['inclusive_seconds']<x['train_only_seconds'] for i,x in enumerate(sc)):raise ValueError('step_clock_counter_or_time')
 if any(x['train_only_seconds']>y['train_only_seconds'] or x['inclusive_seconds']>y['inclusive_seconds'] for x,y in zip(sc,sc[1:])):raise ValueError('step_clock_nonmonotone')
 for key,clock,deadline in [('targets_completed_by_train_only_deadline','train_only_seconds','train_only_deadline_s'),('targets_completed_by_inclusive_deadline','inclusive_seconds','inclusive_deadline_s')]:
  if r[key]!=max([0]+[x['targets'] for x in sc if x[clock]<=p[deadline]]):raise ValueError('deadline_count_mismatch')
 if r['curve'][-1]['dev_bpb']!=r['dev_bpb']:raise ValueError('final_dev_curve_mismatch')
 if r['test_evaluations']!=1 or r['test_used_for_selection'] is not False:raise ValueError('test_selection')
 for k in ['initial_weight_sha256','final_weight_sha256','batch_schedule_sha256']:
  if len(r[k])!=64 or any(c not in '0123456789abcdef' for c in r[k]):raise ValueError('missing_digest')
 if r['initial_weight_sha256']==r['final_weight_sha256']:raise ValueError('weights_unchanged')
 if r['end_utc']<r['start_utc'] or not (r['elapsed_train_seconds']>0):raise ValueError('clock_invalid')
 return r
def aggregate(plan_path,expected_plan_sha,receipt_dir,manifest,expected_manifest_sha):
 p=checked_plan(plan_path,expected_plan_sha)
 raw=Path(manifest).read_bytes()
 if sha(raw)!=expected_manifest_sha:raise ValueError('receipt_manifest_digest_mismatch')
 m=json.loads(raw)
 if m['plan_sha256']!=expected_plan_sha:raise ValueError('manifest_plan_mismatch')
 expected={f'{a}-{s}.json' for a in p['arms'] for s in p['seeds']}
 if set(m['files'])!=expected:raise ValueError('manifest_missing_or_extra_receipts')
 records={}
 for arm in p['arms']:
  out=[]
  for seed in p['seeds']:
   f=f'{arm}-{seed}.json';b=(Path(receipt_dir)/f).read_bytes()
   if sha(b)!=m['files'][f]:raise ValueError('receipt_file_digest_mismatch:'+f)
   r=json.loads(b);validate_run(r,p,expected_plan_sha,arm,seed);out.append(r)
  records[arm]=out
 # For paired arms: initial weights and training target schedule match per seed.
 for j,s in enumerate(p['seeds']):
  if len({rs[j]['initial_weight_sha256'] for rs in records.values()})!=1 or len({rs[j]['batch_schedule_sha256'] for rs in records.values()})!=1:raise ValueError('matched_seed_or_batch_schedule_mismatch')
 # Scalar budget per seed, not sum, because all seed runs individually matched.
 obs={}
 for arm,rs in records.items():
  lows=[r['test_bpb'] for r in rs];lo,hi=envelope(min(lows),max(lows))
  obs[arm]={'study':expected_plan_sha,'arm_id':arm,'config_digest':digest(p['arms'][arm]),'cohort_digest':digest(p['seeds']),'continuation_id':digest([r['continuation_id'] for r in rs]),'metric':p['metric']['id'],'unit':'microbpb','evaluation':'heldout','holdout':digest(p['dataset']['test']),'tokenizer':p['metric']['tokenizer'],'source_manifest':digest(p['source_files']),'device_profile':digest(p['device']),'timing_protocol':p['timing_protocol'],'budget_axis':'tokens','evidence':'point_or_interval','tokens':p['target_tokens_per_seed'],'gpu_ticks':0,'params':p['parameters'],'steps':p['steps_per_seed'],'warmup':p['warmup_steps'],'seeds':len(rs),'lower':lo,'upper':hi}
 return {'observed':obs,'plan':p['gate_plan'],'plan_sha256':expected_plan_sha,'receipt_manifest_sha256':expected_manifest_sha,'run_receipts':records,'interpretation':'integer envelope of observed per-seed held-out scores, not confidence bounds or future coverage; token budget per seed, CPU-only GPU ticks exactly zero'}
