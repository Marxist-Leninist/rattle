#!/usr/bin/env python3
"""Run synthetic self-contained fresh processes; no existing data overwritten."""
import pathlib as P,hashlib,subprocess as S,json,random,array,os,sys,shutil,time,statistics as ST
root=P.Path(__file__).resolve().parent
work=P.Path(sys.argv[1]).resolve();work.mkdir(mode=0o700) # require a fresh directory
assert shutil.disk_usage(work).free>2*1024**3
def avail():
 return int(next(l.split()[1] for l in P.Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')))
rng=random.Random(6201);hi=hashlib.sha256();he=hashlib.sha256()
inp=work/'input.bin'
with inp.open('xb') as f:
 for _ in range(16):
  b=rng.randbytes(1024**2);f.write(b);hi.update(b)
  z=array.array('H',(v+1 for v in b))
  if sys.byteorder!='little':z.byteswap()
  he.update(z.tobytes())
 f.flush();os.fsync(f.fileno())
input_sha=hi.hexdigest();expected=he.hexdigest()
def hash_file(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024**2),b''):h.update(b)
 return h.hexdigest()
assert hash_file(inp)==input_sha
rows=[]
for rep,order in enumerate((('materialized','streamed','spilled'),('streamed','spilled','materialized'),('spilled','materialized','streamed'))):
 for mode in order:
  if avail()<8*1024**2:raise RuntimeError('memory safety stop')
  out=work/f'{rep}-{mode}.out';spill=work/f'{rep}-{mode}.spill'
  x=json.loads(S.check_output([str(root/'physical'),mode,str(inp),str(out),str(spill)],timeout=20))
  assert x['direct'] and out.stat().st_size==32*1024**2
  x['exact']=hash_file(out)==expected
  assert x['exact']
  if mode=='spilled':assert spill.stat().st_size==32*1024**2 and hash_file(spill)==expected
  x['rep']=rep;rows.append(x)
  print(json.dumps(x),flush=True)
  (work/'progress.json').write_text(json.dumps(rows,indent=2))
  time.sleep(.2)
assert hash_file(inp)==input_sha
assert len(rows)==9
k=['elapsed_ns','buffer_capacity_bytes','rss_sampled_peak_kib','pss_sampled_peak_kib','vmhwm_kib','ru_maxrss_kib','read_bytes','write_bytes','cancelled_write_bytes']
med={m:{i:ST.median(r[i] for r in rows if r['mode']==m) for i in k} for m in ('materialized','streamed','spilled')}
res={'input_sha256':input_sha,'output_sha256':expected,'rows':rows,'median':med,'fresh_processes':9,'input_generation':'Python Random(6201).randbytes 16x1MiB, independent uint16 little-endian oracle','kernel_io':'O_DIRECT, fsync, per-process /proc/self/io; no global cache flush; physical disk controller/caching/virtual volume below accounting not inferred'}
(work/'RESULT.json').write_text(json.dumps(res,indent=2)+'\n')
print(json.dumps(med),flush=True)
