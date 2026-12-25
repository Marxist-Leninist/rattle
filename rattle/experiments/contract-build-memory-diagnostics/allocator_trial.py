"""One separately admitted same-cap allocator-policy experiment.
Default is plan-only. Use --execute only after exclusive root compiler lane.
"""
import argparse,hashlib,json,os,pathlib,resource,subprocess,time,signal
CAP=4194304*1024
TUNABLES='glibc.malloc.arena_max=1:glibc.malloc.tcache_count=0:glibc.malloc.top_pad=0:glibc.malloc.trim_threshold=131072'
COMPILER='f33002fbf311d44a0c1d4df229dbcbed5bdb06e401a992fb12f615fdc35747e0'
TIMEOUT=75
MIN_START_KIB=6*1024*1024
MIN_HOST_KIB=3*1024*1024
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        while b:=f.read(1<<20):h.update(b)
    return h.hexdigest()
def memavail():
    for l in pathlib.Path('/proc/meminfo').read_text().splitlines():
        if l.startswith('MemAvailable:'):return int(l.split()[1])
    raise RuntimeError('MemAvailable absent')
def process_metrics(pid):
    out={}
    try:
        for l in pathlib.Path(f'/proc/{pid}/status').read_text().splitlines():
            k,_,v=l.partition(':')
            if k in ('VmPeak','VmSize','VmHWM','VmRSS','VmData','VmStk','VmSwap','Threads'):out[k]=int(v.split()[0])
    except FileNotFoundError:pass
    return out
def main():
    a=argparse.ArgumentParser();a.add_argument('--execute',action='store_true');a.add_argument('--base',type=pathlib.Path,required=True);a.add_argument('--plan',type=pathlib.Path,required=True);a.add_argument('--out',type=pathlib.Path,required=True);v=a.parse_args()
    j=json.loads(v.plan.read_text());assert j['no_execution']
    original=j['commands']['contracts'];cmd=original.copy()
    target=v.out/'core.contracts';cmd[cmd.index('--output')+1]=str(target)
    assert all(x==y for i,(x,y) in enumerate(zip(original,cmd)) if i!=cmd.index('--output')+1)
    meta=dict(original_plan_sha=sha(v.plan),same_compiler=sha(pathlib.Path(cmd[0])),argv_sha=hashlib.sha256(json.dumps(cmd).encode()).hexdigest(),policy=TUNABLES,vas_limit=CAP,threads=1,wall_seconds=TIMEOUT,no_axiom_or_scope_changes=True,no_retry=True)
    assert meta['same_compiler']==COMPILER
    print(json.dumps(meta,sort_keys=True))
    if not v.execute:return
    if memavail()<MIN_START_KIB:raise SystemExit('host admission')
    # Root owns exclusive lane; do not start if another actual Rattle binary found.
    for p in pathlib.Path('/proc').iterdir():
        if not p.name.isdigit():continue
        try:
            if os.path.samefile(p/'exe',cmd[0]):raise SystemExit(f'competing compiler pid {p.name}')
        except (FileNotFoundError,PermissionError,ProcessLookupError):pass
    # Source identity and exact checked source closure.
    repo=v.base/'rattle-upstream';assert subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()=='3237c1496bb7566637d2bacf51c67d8c984d4e56'
    for rel,h in j['source_manifest'].items():assert sha(repo/rel)==h,rel
    v.out.mkdir(mode=0o700,parents=False,exist_ok=False)
    (v.out/'admission.json').write_text(json.dumps(meta,sort_keys=True)+'\n')
    env=dict(os.environ);env['GLIBC_TUNABLES']=TUNABLES
    cpus=os.sched_getaffinity(0);cpu=min(cpus)
    def bounded():
        resource.setrlimit(resource.RLIMIT_AS,(CAP,CAP));os.sched_setaffinity(0,{cpu});os.nice(19)
    start=time.monotonic();reason='completed'
    with (v.out/'contracts.log').open('wb') as log,(v.out/'memory.jsonl').open('w') as trace:
        p=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,env=env,preexec_fn=bounded,start_new_session=True)
        while p.poll() is None:
            elapsed=time.monotonic()-start;available=memavail();metrics=process_metrics(p.pid)
            trace.write(json.dumps(dict(elapsed=elapsed,host_available_kib=available,cpu=cpu,sidecars=[k for k in ('below','layouts','records') if pathlib.Path(str(target)+'.'+k).is_file()],**metrics))+'\n');trace.flush()
            if elapsed>TIMEOUT or available<MIN_HOST_KIB:
                reason='deadline' if elapsed>TIMEOUT else 'host memory guard'
                p.terminate()
                try:p.wait(timeout=2)
                except subprocess.TimeoutExpired:p.kill();p.wait()
                break
            time.sleep(.25)
        rc=p.wait()
    files={}
    for p in v.out.iterdir():
        if p.is_file():files[p.name]={'sha':sha(p),'bytes':p.stat().st_size}
    result=dict(rc=rc,reason=reason,time_s=time.monotonic()-start,child_peak_rss_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,files=files,complete_contract_output=all(pathlib.Path(str(target)+s).is_file() for s in ('','.below','.layouts','.records')))
    (v.out/'result.json').write_text(json.dumps(result,sort_keys=True)+'\n');print(json.dumps(result,sort_keys=True))
    if rc or not result['complete_contract_output']:raise SystemExit(1)
    # Success only means actual contract step passed; require downstream theorem/MIR and semantic controls.
if __name__=='__main__':main()
