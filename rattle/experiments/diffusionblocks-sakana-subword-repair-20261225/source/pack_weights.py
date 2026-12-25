from pathlib import Path
import torch,json,hashlib
from safetensors.torch import save_file,load_file
P=Path(__file__).resolve().parent;S=P.parent/'dot-sakana-subword-k32-20261225'
torch.set_num_threads(1)
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
records=[]
for folder,tag in [('results_repair_pilot','pilot'),('results_repair_confirm','confirm')]:
 for p in sorted((S/folder).glob('*.json')):
  if p.name=='fresh_comparison.json':continue
  j=json.loads(p.read_text())
  assert j['test_not_scored'] and j['best_dev_test'] is None and j['final_test'] is None
  for kind in ('best','final'):
   cp=p.with_suffix('.'+kind+'.pt');assert sha(cp)==j[kind+'_sha256']
   obj=torch.load(cp,map_location='cpu',weights_only=True)
   state={k:t.detach().contiguous().clone() for k,t in obj['model'].items()}
   assert state and all(torch.isfinite(t).all() for t in state.values() if t.is_floating_point())
   q=P/'weights'/f'{tag}-{p.stem}-{kind}.safetensors'
   assert not q.exists();save_file(state,str(q),metadata={'raw_checkpoint_sha256':sha(cp),'state':kind,'seed':str(j['seed']),'candidate':j['candidate']})
   got=load_file(str(q),device='cpu');assert set(got)==set(state) and all(torch.equal(got[k],v) for k,v in state.items())
   records.append({'path':str(q.relative_to(P)),'bytes':q.stat().st_size,'sha256':sha(q),'raw_checkpoint_sha256':sha(cp),'tensors':len(state)})
assert len(records)==10
(P/'weights_manifest.json').write_text(json.dumps(records,indent=2,sort_keys=True)+'\n')
