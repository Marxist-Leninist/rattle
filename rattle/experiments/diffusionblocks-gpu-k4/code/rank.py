"""Recompute all measured K4 comparisons and exploratory uniform-byte-baseline index."""
import csv,json,pathlib,statistics
R=pathlib.Path(__file__).resolve().parent.parent
rows=[]
for p in sorted((R/'results').glob('*.json')):
 o=json.loads(p.read_text());protocol,label,seed=p.stem.split('-')
 b=o['test']['predictive_bpb'];s=o['training_wall_s']
 rows.append(dict(protocol=protocol,arm=label,seed=int(seed),steps=o['steps'],target_bytes=o['tokens'],parameters=o['parameters'],test_bpb=b,dev_bpb=o['dev']['predictive_bpb'],training_seconds=s,modeled_matmul_flops=o['modeled_matmul_flops'],allocated_vram_bytes=o['train_cuda_peak_allocated_bytes'],reserved_vram_bytes=o['train_cuda_peak_reserved_bytes'],index_raw=(8-b)/s,checkpoint_sha256=o['checkpoint_sha256']))
assert len(rows)==24
groups=[]
for protocol in ('tokens','compute'):
 subset=[r for r in rows if r['protocol']==protocol]
 for seed in (6201,6202,6203):
  a=[r for r in subset if r['seed']==seed];best=max(r['index_raw'] for r in a)
  for r in a:r['index_normalized_within_seed_protocol']=100*r['index_raw']/best
 members=[]
 for arm in ('standard','loop','diffusion','param'):
  a=[r for r in subset if r['arm']==arm]
  m=lambda k:statistics.mean(r[k] for r in a)
  members.append(dict(protocol=protocol,arm=arm,seeds=len(a),steps=a[0]['steps'],target_bytes=a[0]['target_bytes'],parameters=a[0]['parameters'],mean_test_bpb=m('test_bpb'),mean_dev_bpb=m('dev_bpb'),mean_training_seconds=m('training_seconds'),mean_modeled_matmul_flops=m('modeled_matmul_flops'),mean_allocated_vram_bytes=m('allocated_vram_bytes'),mean_raw_score=m('index_raw')))
 best=max(r['mean_raw_score'] for r in members)
 for r in members:r['normalized_index']=100*r['mean_raw_score']/best
 groups.extend(sorted(members,key=lambda r:-r['normalized_index']))
for name,items in [('index-per-seed.csv',rows),('index-summary.csv',groups)]:
 with (R/'results'/name).open('w',newline='') as f:
  wr=csv.DictWriter(f,fieldnames=list(items[0]));wr.writeheader();wr.writerows(items)
for g in groups:
 print(g['protocol'],g['arm'],f"{g['mean_test_bpb']:.6f}",f"{g['mean_training_seconds']:.6f}",f"{g['normalized_index']:.2f}")
