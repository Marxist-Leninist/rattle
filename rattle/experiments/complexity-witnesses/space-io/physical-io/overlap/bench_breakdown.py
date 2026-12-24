#!/usr/bin/env python3
"""Sweep trusted synthetic fixture, reused input, new exclusive outputs only."""
import pathlib as P,hashlib,subprocess as S,json,sys,shutil,time,statistics as ST
root=P.Path(__file__).resolve().parent
kind=sys.argv[1];assert kind in ('c','bf16')
prior=P.Path(sys.argv[2]).resolve();work=P.Path(sys.argv[3]).resolve()
work.mkdir(mode=0o700)
assert shutil.disk_usage(work).free>2*1024**3
r=json.loads((prior/'RESULT.json').read_text())
inp=prior/'input.bin';expected=r['output_sha256']
def h(p):
 d=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024**2),b''):d.update(b)
 return d.hexdigest()
assert h(inp)==r['input_sha256']
library=[]
if kind=='bf16':
 lib=P.Path(sys.argv[4]).resolve();assert h(lib)==r['rattle_dso_sha256']=='39249576a759c18c199c214d7049250768f4eca4e475a1061b739d0ea330ca00';library=[str(lib)]
assert kind=='bf16'
exe=root/'physical_bf16_timed'
variants=[0,64,256,1024,4096] if kind=='c' else [0,64,256,1024] # 4096 == full input for BF16
rows=[]
for rep in range(3):
 shift=rep*2%len(variants);order=variants[shift:]+variants[:shift]
 for k in order:
  avail=int(next(l.split()[1] for l in P.Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')))
  assert avail>=8*1024**2
  out=work/f'{rep}-{k}.out';spill=work/f'{rep}-{k}.spill'
  x=json.loads(S.check_output([str(exe),'materialized' if k==0 else 'streamed',str(inp),str(out),str(spill),*library,str(k)],timeout=20))
  assert x['direct'] and out.stat().st_size==(32 if kind=='c' else 16)*1024**2
  assert x['buffer_capacity_bytes']==(inp.stat().st_size if k==0 else k*1024)*(3 if kind=='c' else 5)
  x['exact']=h(out)==expected;assert x['exact']
  assert x['read_calls']>=inp.stat().st_size//(x['buffer_capacity_bytes']//5) and x['write_calls']>=inp.stat().st_size//(x['buffer_capacity_bytes']//5)
  assert x['sync_calls']==1
  x['other_ns']=x['elapsed_ns']-sum(x[i] for i in ('read_ns','write_ns','compute_ns','sync_ns'));assert x['other_ns']>=0
  x['chunk_kib']=k or inp.stat().st_size//1024;x['rep']=rep;rows.append(x)
  print(json.dumps(x),flush=True)
  (work/'progress.json').write_text(json.dumps(rows,indent=2))
  time.sleep(.2)
assert h(inp)==r['input_sha256']
metrics=['elapsed_ns','buffer_capacity_bytes','rss_sampled_peak_kib','pss_sampled_peak_kib','vmhwm_kib','read_bytes','write_bytes','cancelled_write_bytes','read_ns','write_ns','compute_ns','sync_ns','read_calls','write_calls','compute_calls','sync_calls','other_ns']
med={}
for k in variants:
 a=[v for v in rows if v['mode']==('materialized' if k==0 else 'streamed') and (not k or v['chunk_kib']==k)]
 assert len(a)==3
 med[str(a[0]['chunk_kib'])]={i:ST.median(v[i] for v in a) for i in metrics}
 med[str(a[0]['chunk_kib'])]['mode']=a[0]['mode']
res={'kind':kind,'input_sha256':r['input_sha256'],'output_sha256':expected,'prior_result_sha256':h(prior/'RESULT.json'),'rows':rows,'median_by_chunk_kib':med,'repeats':3,'fresh_processes':len(rows),'direct':True,'mode':'rotating fixed order, each repeat includes all chunk sizes'}
if library:res['rattle_dso_sha256']=h(P.Path(library[0]))
(work/'RESULT.json').write_text(json.dumps(res,indent=2)+'\n');print(json.dumps(med),flush=True)
