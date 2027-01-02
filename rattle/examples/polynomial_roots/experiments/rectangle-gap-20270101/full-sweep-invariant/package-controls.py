import pathlib,sys,subprocess,resource,os,time,signal,json,tempfile,shutil
p=pathlib.Path(__file__).resolve().parent;k=pathlib.Path(sys.argv[1]).resolve();mode=sys.argv[2];assert mode in ('test','run','prove');case=pathlib.Path(sys.argv[3]).resolve() if len(sys.argv)>3 else p;name=mode+'-'+case.name
tmp=None;work=case
if mode=='test' and any((par/'MODULE.bazel').exists() for par in case.parents):
 tmp=tempfile.TemporaryDirectory(prefix='rattle-ctrl-');work=pathlib.Path(tmp.name)/case.name;shutil.copytree(case,work,ignore=shutil.ignore_patterns('package-*'))
command=[str(k/'cargo-rattle'),mode,'--offline','-j','1','--compiler',str(k),'--target-dir',str(work/('package-'+mode))]+(['--no-cache','--no-unfold'] if mode=='prove' else [])
def mem():return int(next(x.split()[1] for x in pathlib.Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))
for _ in range(3):assert mem()>=4*1024*1024;time.sleep(.5)
def prep():resource.setrlimit(resource.RLIMIT_AS,(4<<30,4<<30));os.nice(19);os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
def group_rss(pg):
 total=0
 for x in pathlib.Path('/proc').iterdir():
  if not x.name.isdecimal():continue
  try:
   s=(x/'stat').read_text().rsplit(')',1)[1].split();g=int(s[2]);rss=int(s[21])*os.sysconf('SC_PAGE_SIZE')//1024
   if g==pg:total+=max(0,rss)
  except (FileNotFoundError,ProcessLookupError,ValueError,IndexError,PermissionError):pass
 return total
start=time.monotonic();stop=None;peak=0
try:
 with (p/(name+'.log')).open('xb') as out:
  r=subprocess.Popen(command,cwd=work,stdout=out,stderr=subprocess.STDOUT,preexec_fn=prep,start_new_session=True)
  while r.poll() is None:
   peak=max(peak,group_rss(r.pid))
   if peak>1500000:stop='rss-limit'
   elif mem()<4*1024*1024:stop='host-headroom'
   elif time.monotonic()-start>180:stop='timeout'
   if stop:os.killpg(r.pid,signal.SIGKILL);break
   time.sleep(.1)
  rc=r.wait()
finally:
 if tmp is not None:tmp.cleanup()
receipt={'rc':rc,'seconds':time.monotonic()-start,'sampled_group_rss_kib':peak,'stop':stop};(p/(name+'-receipt.json')).write_text(json.dumps(receipt,indent=2));print(receipt);sys.exit(0 if stop is None and rc==(101 if mode=='prove' else 0) else 1)
