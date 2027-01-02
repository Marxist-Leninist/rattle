import os,pathlib,subprocess,time,json,resource,statistics,hashlib,sys
root=pathlib.Path(__file__).resolve().parent
exe=pathlib.Path(sys.argv[1]).resolve() if len(sys.argv)>1 else root/'package-build/debug/poly_roots'
def mem(): return int(next(x.split()[1] for x in pathlib.Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))
def pre():
 resource.setrlimit(resource.RLIMIT_AS,(4<<30,4<<30))
 os.nice(19);os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
rows=[]
for shape in ['touching-x','shared-x']:
 for n in [256,1024]:
  results={k:[] for k in ['old','new']}
  for repeat in range(4):
   for method in (['old','new'] if repeat%2==0 else ['new','old']):
    assert mem()>=8*1024*1024
    start=time.monotonic()
    r=subprocess.run([str(exe),'rank-bench-'+method,shape,str(n)],preexec_fn=pre,timeout=30,capture_output=True)
    elapsed=time.monotonic()-start
    assert r.returncode==0,(method,shape,n,r.returncode,r.stderr)
    if repeat:results[method].append(elapsed)
  old,new=[statistics.median(results[k]) for k in ['old','new']]
  rows.append({'shape':shape,'n':n,'seconds':results,'median_old':old,'median_new':new,'speedup':old/new})
  print(rows[-1],flush=True)
(root/'bench-receipt.json').write_text(json.dumps({'executable_sha256':hashlib.sha256(exe.read_bytes()).hexdigest(),'mode':'debug native, one pinned core; process startup+box construction+disjointness only, 1 warmup + 3 alternating repetitions each','rows':rows},indent=2))
