#!/usr/bin/env python3
import pathlib as P,hashlib,subprocess as S,json,sys,shutil,time,statistics as ST
root=P.Path(__file__).resolve().parent
prior=P.Path(sys.argv[1]).resolve();work=P.Path(sys.argv[2]).resolve();lib=P.Path(sys.argv[3]).resolve()
work.mkdir(mode=0o700)
assert shutil.disk_usage(work).free>2*1024**3
r=json.loads((prior/'RESULT.json').read_text());inp=prior/'input.bin';expected=r['output_sha256']
def h(p):
 d=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024**2),b''):d.update(b)
 return d.hexdigest()
assert h(inp)==r['input_sha256'] and h(lib)==r['rattle_dso_sha256']=='39249576a759c18c199c214d7049250768f4eca4e475a1061b739d0ea330ca00'
rows=[]
for rep in range(3):
 for workers in ((1,2) if rep%2==0 else (2,1)):
  assert int(next(x.split()[1] for x in P.Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))>=8*1024**2
  out=work/f'{rep}-{workers}.out'
  row=json.loads(S.check_output([str(root/'physical_bf16_pipeline'),str(workers),str(inp),str(out),str(lib)],timeout=20))
  assert row['workers']==workers and row['buffer_capacity_bytes']==1310720
  assert row['input_bytes']==4194304 and row['output_bytes']==16777216 and out.stat().st_size==row['output_bytes']
  row['exact']=h(out)==expected;assert row['exact']
  row['rep']=rep;rows.append(row);print(json.dumps(row),flush=True)
  (work/'progress.json').write_text(json.dumps(rows,indent=2))
  time.sleep(.25)
assert h(inp)==r['input_sha256'] and len(rows)==6
metrics=['elapsed_ns','setup_ns','worker_wall_ns','sync_ns','read_sum_ns','write_sum_ns','compute_sum_ns','read_calls','write_calls','compute_calls','vmhwm_kib','pss_sampled_peak_kib','read_bytes','write_bytes','cancelled_write_bytes']
med={str(n):{k:ST.median(x[k] for x in rows if x['workers']==n) for k in metrics} for n in (1,2)}
diff=[next(x['elapsed_ns'] for x in rows if x['rep']==i and x['workers']==2)-next(x['elapsed_ns'] for x in rows if x['rep']==i and x['workers']==1) for i in range(3)]
res={'input_sha256':r['input_sha256'],'output_sha256':expected,'rattle_dso_sha256':h(lib),'rows':rows,'median':med,'paired_two_minus_one_ns':diff,'payload_capacity_bytes':1310720,'scope':'Two workers own disjoint pread/pwrite output extents, same total payload; thread stack/runtime overhead separately observed. Per-worker phase sum may overlap wall; no device-level speed assumption.'}
(work/'RESULT.json').write_text(json.dumps(res,indent=2)+'\n');print(json.dumps(med),flush=True)
