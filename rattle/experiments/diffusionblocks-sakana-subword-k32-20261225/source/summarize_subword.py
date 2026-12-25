"""Independent aggregate of complete matched subword K32 experiment."""
import pathlib,json,statistics,math,hashlib
import numpy as np
P=pathlib.Path(__file__).resolve().parent;R=P/'results_subword'
ARMS=('standard','loop','huginn','diffusion_1pass','diffusion_2pass');SEEDS=(6201,6202,6203)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
D={}
for arm in ARMS+('teacher',):
 for seed in ((6201,) if arm=='teacher' else SEEDS):
  f=R/f'{arm}-{seed}.json';d=json.loads(f.read_bytes()); assert d['arm']==arm and d['seed']==seed and d['workspace']==':4096:8'
  for kind in ('best','final'):assert sha(f.with_suffix('.'+kind+'.pt'))==d[kind+'_sha256']
  D[(arm,seed)]=d
for key in ('dev_plan_sha256','test_plan_sha256','token_manifest_sha256','workspace','gemm_sha'):
 assert len({x[key] for x in D.values()})==1
assert all(x['best_dev_test']['tokens']==48*32 and len(x['best_dev_test']['document_window_nll_nats'])==48 for x in D.values())
assert len({x['best_dev_test']['bytes'] for x in D.values()})==1
def mean(a):return float(statistics.mean(a))
summary={}
for arm in ARMS:
 a=[D[(arm,s)] for s in SEEDS]; q=[x['best_dev_test'] for x in a]
 rec={'params':a[0]['params'],'steps_mean':mean([x['steps'] for x in a]),'train_s_mean':mean([x['train_s'] for x in a]),'inclusive_s_mean':mean([x['inclusive_s'] for x in a]),'train_ms_step_mean':mean([1000*x['train_s']/x['steps'] for x in a]),'train_tokens_per_s_mean':mean([x['target_tokens']/x['train_s'] for x in a]),'inclusive_tokens_per_s_mean':mean([x['target_tokens']/x['inclusive_s'] for x in a]),'peak_MiB_mean':mean([x['peak_allocated']/2**20 for x in a]),'best_dev_heldout_BPT_mean':mean([x['bits_per_token'] for x in q]),'best_dev_heldout_BPB_mean':mean([x['bits_per_target_byte'] for x in q]),'best_dev_heldout_per_seed_BPT':[x['bits_per_token'] for x in q],'final_heldout_BPT_mean':mean([x['final_test']['bits_per_token'] for x in a]),'best_dev_test_draws':q[0]['draws'],'sustained_thresholds':{}}
 if arm.startswith('diffusion'):rec.update(one_step_BPT_mean=mean([x['one_step_bpt'] for x in q]),deterministic_K32_BPT_mean=mean([x['deterministic_k32_bpt'] for x in q]))
 for threshold in ('10.0','9.0','8.0','7.0'):
  hits=[x['sustained_crossing_inclusive'][threshold] for x in a]
  rec['sustained_thresholds'][threshold]={'hits':sum(x is not None for x in hits),'inclusive_s_per_seed':[None if x is None else x['inclusive_s'] for x in hits],'train_s_per_seed':[None if x is None else x['train_s'] for x in hits]}
 summary[arm]=rec
paired={}
rng=np.random.default_rng(445)
for arm in ('standard','loop','huginn'):
 for seed in SEEDS:
  a=np.asarray(D[('diffusion_2pass',seed)]['best_dev_test']['document_window_nll_nats'])
  b=np.asarray(D[(arm,seed)]['best_dev_test']['document_window_nll_nats']);delta=(a-b)/math.log(2)
  idx=rng.integers(0,len(delta),(2000,len(delta)));ci=np.quantile(delta[idx].mean(1),[.025,.975])
  paired[f'2pass_vs_{arm}_{seed}']={'delta_BPT':float(delta.mean()),'paired_doc_bootstrap95_BPT':[float(v) for v in ci],'docs':48,'conditional_on_frozen_draws_and_models':True}
# Explicit crossing ratios for seeds where both qualify.
ratios={}
for arm in ('standard','loop','huginn'):
 for threshold in ('10.0','9.0','8.0','7.0'):
  vals=[]
  for seed in SEEDS:
   a=D[('diffusion_2pass',seed)]['sustained_crossing_inclusive'][threshold];b=D[(arm,seed)]['sustained_crossing_inclusive'][threshold]
   if a is not None and b is not None:vals.append(b['inclusive_s']/a['inclusive_s'])
  ratios[arm+'_'+threshold]={'matched_hits':len(vals),'inclusive_speedup_mean':None if not vals else mean(vals),'per_seed':vals}
res={'schema':'scagi.subword-sakana-k32.aggregate.v1','runs':15,'teacher_completed_separate':True,'params_not_matched':'standard has 32 unique blocks and larger parameter count; tied and diffusion shared models smaller. Same width128, T32, B2, exact 4096-prefix cl100k merge vocabulary, same training-only budget60s/hardware/data/seed/LR, fixed dev and test docs.','metric':'exact same token path and target byte denominator; AR categorical log likelihood vs finite M4 target-free per-conditional probability mixture, not exact continuous diffusion marginal. No cross-tokenizer comparison or raw NELBO ranking.','summary':summary,'paired_doc_bootstrap':paired,'threshold_speedups':ratios,'test_documents':48,'test_target_tokens':D[('standard',6201)]['best_dev_test']['tokens'],'test_target_bytes':D[('standard',6201)]['best_dev_test']['bytes'],'token_manifest_sha256':D[('standard',6201)]['token_manifest_sha256'],'teacher_dev_best_BPT':min(x['bits_per_token'] for x in D[('teacher',6201)]['curve']),'teacher_test_BPT':D[('teacher',6201)]['best_dev_test']['bits_per_token']}
if (R/'teacher_generation.json').is_file():res['teacher_generation']=json.loads((R/'teacher_generation.json').read_text())
(P/'aggregate_subword.json').write_text(json.dumps(res,indent=2,sort_keys=True)+'\n');print(json.dumps({'summary':summary,'threshold_speedups':ratios,'teacher_dev_best_BPT':res['teacher_dev_best_BPT'],'test_target_bytes':res['test_target_bytes']}),flush=True)

