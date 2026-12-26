import os,sys,subprocess,resource,time,json,pathlib
log=pathlib.Path(sys.argv[1]);start=time.perf_counter()
with log.open("x") as f:
 p=subprocess.run(sys.argv[2:],stdout=f,stderr=subprocess.STDOUT)
r=resource.getrusage(resource.RUSAGE_CHILDREN)
print(json.dumps({"rc":p.returncode,"elapsed_s":time.perf_counter()-start,"max_rss_kib":r.ru_maxrss},sort_keys=True))
sys.exit(0 if p.returncode==0 else 1)
