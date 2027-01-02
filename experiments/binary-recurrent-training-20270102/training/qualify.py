import pathlib,json,subprocess,resource,os,time,signal,hashlib,sys
p=pathlib.Path(__file__).resolve().parent;kit=pathlib.Path(sys.argv[1]).resolve();k=kit/'prove';c=k/'prebuilt/library/core';recipe=json.loads((k/'recipe.json').read_text());out=p/'native-proof';out.mkdir(exist_ok=False)
assert hashlib.sha256((p/'replay.rt').read_bytes()).hexdigest()=='fde4c741c59c86fac0853019fd715a14d85d3ca1205483160c74da2cd4152bfb'
def mem():return int(next(x.split()[1] for x in pathlib.Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))
for i in range(3):assert mem()>=8*1024*1024;time.sleep(.5)
def logic(linux=False):
 label='//bazel:checked_linux_logic' if linux else '//bazel:checked_logic';a=next(z['args'] for z in recipe if z['mnemonic']=='RattleLogic' and z['label']==label);result=['--logic-hashes',str(k/('linux_logic.hashes' if linux else 'logic.hashes')),'--checked-logic',str(k/'prebuilt'/('checked_linux_logic' if linux else 'checked_logic'))]
 for i,x in enumerate(a):
  if x=='--logic':n,r=a[i+1].split('=',1);result+=['--logic',n+'='+str(k/'source'/r)]
 return result
base=['--threads','1','--crate-name','binary_shared_gradient','--library-crates','core'];core=['--interface',str(c/'core.rti'),'--contracts',str(c/'core.contracts')];common=base+logic();receipts=[]
def prep():
 resource.setrlimit(resource.RLIMIT_AS,(4<<30,4<<30));os.nice(19);os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
def rss(pid):
 try:return int(next(x.split()[1] for x in pathlib.Path(f'/proc/{pid}/status').read_text().splitlines() if x.startswith('VmRSS:')))
 except (FileNotFoundError,ProcessLookupError,StopIteration):return 0
def run(name,args):
 argv=[str(kit/'rattle')]+args;(out/(name+'.argv.json')).write_text(json.dumps(argv));t=time.monotonic();peak=0;stop=None
 with (out/(name+'.log')).open('wb') as f:
  q=subprocess.Popen(argv,cwd=p,stdout=f,stderr=subprocess.STDOUT,preexec_fn=prep,start_new_session=True)
  while q.poll() is None:
   peak=max(peak,rss(q.pid))
   if peak>990000:stop='rss-limit'
   elif mem()<8*1024*1024:stop='host-headroom'
   elif time.monotonic()-t>100:stop='timeout'
   if stop:
    try:os.killpg(q.pid,signal.SIGKILL)
    except ProcessLookupError:pass
    break
   time.sleep(.1)
  rc=q.wait()
 rec=dict(name=name,rc=rc,seconds=round(time.monotonic()-t,3),sampled_peak_rss_kib=peak,stop=stop);receipts.append(rec);print(rec,flush=True);(out/'run-receipts.json').write_text(json.dumps(receipts,indent=2)+'\n');return rc,stop
th=out/'replay.theorem';ty=out/'replay.typing';elf=out/'replay.elf'
if run('theorem',['theorem']+common+core+['--antt','Lib.antt='+str(p/'Lib.antt'),'--output',str(th),str(p/'replay.rt')])!=(0,None):raise SystemExit(1)
if run('typing',['typing']+common+['--output',str(ty),str(th)])!=(0,None):raise SystemExit(2)
if run('verdict',['verdict']+base+logic(True)+['--no-fallback','--output',str(elf),str(c/'core.theorem'),str(th)])!=(0,None):raise SystemExit(3)
r=subprocess.run([str(elf)],timeout=3);assert r.returncode==42;(out/'native.exit').write_text(str(r.returncode)+'\n')
for name in ['wrong-owner','wrong-update','wrong-gradient','wrong-packing']:
 dest=out/(name+'.theorem');rc,stop=run(name,['theorem']+common+core+['--antt','Lib.antt='+str(p/'Lib.antt'),'--output',str(dest),str(p/(name+'.rt'))]);assert rc==1 and stop is None and not dest.exists(),name
