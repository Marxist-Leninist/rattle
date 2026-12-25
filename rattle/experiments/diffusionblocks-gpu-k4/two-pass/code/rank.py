import csv,json,pathlib,statistics
R=pathlib.Path(__file__).resolve().parent.parent
rows=[]
for src,two in [(R/'results',True),(R.parent/'k16'/'results',False)]:
 if not src.exists() and not two:src=R.parent/'release-k16'/'results'
 for p in sorted(src.glob('*.json')):
  o=json.loads(p.read_text());protocol,label,seed=p.stem.split('-')
  if two: assert o['local_passes']==2 and not o['cross_pass_bptt'];label='diffusion-two'
  else: assert o['effective_core_depth']==16
  b=o['test']['predictive_bpb'];s=o['training_wall_s'];w=o['wall_including_dev_s'];t=o['first_observed_target'] or {}
  rows.append(dict(protocol=protocol,arm=label,seed=int(seed),steps=o['steps'],target_bytes=o['tokens'],parameters=o['parameters'],test_bpb=b,dev_bpb=o['dev']['predictive_bpb'],training_seconds=s,including_probe_seconds=w,modeled_matmul_flops=o['modeled_matmul_flops'],allocated_vram_bytes=o['train_cuda_peak_allocated_bytes'],reserved_vram_bytes=o['train_cuda_peak_reserved_bytes'],index_raw=(8-b)/s,inclusive_index_raw=(8-b)/w,first_dev_target_step=t.get('step'),first_dev_target_training_s=t.get('training_seconds'),first_dev_target_inclusive_s=t.get('wall_including_dev_seconds'),first_dev_target_flops=t.get('modeled_matmul_flops'),checkpoint_sha256=o['checkpoint_sha256']))
assert len(rows)==45
groups=[]
for protocol in ('tokens','compute','wall'):
 subset=[r for r in rows if r['protocol']==protocol]
 for seed in (6201,6202,6203):
  a=[r for r in subset if r['seed']==seed];assert len(a)==5
  for k in ('index_raw','inclusive_index_raw'):
   best=max(r[k] for r in a)
   for r in a:r[k+'_norm']=100*r[k]/best
 members=[]
 for arm in ('standard','loop','diffusion','param','diffusion-two'):
  a=[r for r in subset if r['arm']==arm];assert len(a)==3
  m=lambda k:statistics.mean(r[k] for r in a)
  members.append(dict(protocol=protocol,arm=arm,seeds=len(a),mean_steps=m('steps'),mean_target_bytes=m('target_bytes'),parameters=a[0]['parameters'],mean_test_bpb=m('test_bpb'),mean_dev_bpb=m('dev_bpb'),mean_training_seconds=m('training_seconds'),mean_including_probe_seconds=m('including_probe_seconds'),mean_modeled_matmul_flops=m('modeled_matmul_flops'),mean_allocated_vram_bytes=m('allocated_vram_bytes'),mean_raw_score=m('index_raw'),mean_inclusive_raw_score=m('inclusive_index_raw')))
 for k in ('mean_raw_score','mean_inclusive_raw_score'):
  best=max(r[k] for r in members)
  for r in members:r[k+'_norm']=100*r[k]/best
 groups.extend(sorted(members,key=lambda r:-r['mean_raw_score_norm']))
for name,items in [('index-per-seed.csv',rows),('index-summary.csv',groups)]:
 with (R/'results'/name).open('w',newline='') as f:
  wr=csv.DictWriter(f,fieldnames=list(items[0]));wr.writeheader();wr.writerows(items)
for g in groups:print(g['protocol'],g['arm'],f"{g['mean_test_bpb']:.6f}",f"{g['mean_training_seconds']:.6f}",f"{g['mean_including_probe_seconds']:.6f}",f"{g['mean_raw_score_norm']:.2f}",f"{g['mean_inclusive_raw_score_norm']:.2f}")
