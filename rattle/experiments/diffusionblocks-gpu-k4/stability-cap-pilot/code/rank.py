import csv,json,pathlib
R=pathlib.Path(__file__).resolve().parent.parent
src=R.parent/'k16'/'results';two=R.parent/'two-pass'/'results'
if not src.exists():src=R.parent/'release-k16'/'results'
if not two.exists():two=R.parent/'release-two'/'results'
files=[('standard',src/'wall-standard-6201.json'),('loop',src/'wall-loop-6201.json'),('param',src/'wall-param-6201.json'),('diffusion-original',src/'wall-diffusion-6201.json'),('diffusion-two',two/'wall-diffusion-6201.json'),('diffusion-cap',R/'results'/'wall-diffusion-6201.json')]
rows=[]
for label,p in files:
 o=json.loads(p.read_text());assert o['protocol']=='wall' and o['seed']==6201 and o['effective_core_depth']==16
 b=o['test']['predictive_bpb'];t=o['training_wall_s'];w=o['wall_including_dev_s'];q=o['first_observed_target'] or {}
 rows.append(dict(arm=label,seed=6201,steps=o['steps'],parameters=o['parameters'],test_bpb=b,dev_bpb=o['dev']['predictive_bpb'],training_seconds=t,including_probe_seconds=w,modeled_matmul_flops=o['modeled_matmul_flops'],allocated_vram_bytes=o['train_cuda_peak_allocated_bytes'],first_dev_step=q.get('step'),first_dev_train_s=q.get('training_seconds'),first_dev_inclusive_s=q.get('wall_including_dev_seconds'),index_raw=(8-b)/t,inclusive_raw=(8-b)/w))
for key in ('index_raw','inclusive_raw'):
 best=max(x[key] for x in rows)
 for x in rows:x[key+'_norm']=100*x[key]/best
with (R/'results'/'single-seed-final-ranking.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(sorted(rows,key=lambda r:-r['index_raw_norm']))
for x in rows:print(x['arm'],x['test_bpb'],round(x['index_raw_norm'],2),round(x['inclusive_raw_norm'],2))
