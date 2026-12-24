import os,pathlib as P,subprocess as S,time,json,hashlib,signal
root=P.Path(__file__).resolve().parent;R=P.Path(os.environ['RATTLE']);core=P.Path(os.environ['CORE'])
main=(root/'main.rt').read_text();assert (root/'quality.rt').read_text()==main[:main.index('fn main()->u8')] and (root/'quality/hardware.rt').read_bytes()==(root/'hardware.rt').read_bytes()
pin={'compiler':'31a995f7e315c61d8dee2a4fbb08c4a20ef73233ee831d7730bd2f46b606587a','rti':'c2b423980e2b75b76e4e66dac6e4447475337d19b05a98ebfd02340a678ac8d4','rtc':'0676de20926c7ad44906c423594126be457b53fb0c90a1edff42602e17d53d5a','rtg':'1de05dea071a03c782dae95a7395bf1c83681e4a62e269855846554e4054682f','rto':'baaa495148f7f3725d4b419eb3e0c66b84b3ad66edb06536050a7c32b49ccdfb'}
def h(p):
 d=hashlib.sha256()
 with P.Path(p).open("rb") as f:
  for b in iter(lambda:f.read(1048576),b""):d.update(b)
 return d.hexdigest()
assert h(R)==pin['compiler'] and all(h(core/f'core.{k}')==pin[k] for k in ('rti','rtc','rtg','rto'))
commands=[
 ('bodies',[R,'bodies','--threads','1','--crate-name','neural_quality','--library-crates','core','--interface',core/'core.rti','--codegen-interface',core/'core.rtc','--output','quality.rtb','export.rt']),
 ('object',[R,'object','-O3','--no-fallback','--threads','1','--crate-name','neural_quality','--library-crates','core','--output','quality.rto','quality.rtb',core/'core.rtg']),
 ('imports',[R,'imports','--crate-name','neural_quality','--output','quality-imports.o',core/'core.rto','quality.rto']),
 ('base',['cc','-shared','-Wl,-z,nodelete','quality-imports.o','-pthread','-o','quality-base.so']),
 ('link',[R,'link','--unproved','--crate-name','neural_quality','--output','neural-quality.so','--image','quality-base.so',core/'core.rto','quality.rto'])]
def avail():return int(next(x.split()[1] for x in P.Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))
rows=[]
for name,cmd in commands:
 if avail()<12582912:raise RuntimeError('admission below 12GiB')
 t=time.monotonic();rssmax=0
 with (root/('build-'+name+'.log')).open('wb') as f:
  proc=S.Popen(list(map(str,cmd)),cwd=root,stdout=f,stderr=S.STDOUT,start_new_session=True)
  while proc.poll() is None:
   try:rss=int(next(x.split()[1] for x in P.Path(f'/proc/{proc.pid}/status').read_text().splitlines() if x.startswith('VmRSS:')))
   except (OSError,StopIteration):rss=0
   rssmax=max(rssmax,rss)
   if rss>990000 or avail()<8388608 or time.monotonic()-t>45:
    os.killpg(proc.pid,signal.SIGTERM);proc.wait(timeout=5);break
   time.sleep(.1)
  proc.wait()
 rows.append({'step':name,'rc':proc.returncode,'seconds':time.monotonic()-t,'peak_sampled_rss_kib':rssmax});print(rows[-1],flush=True)
 (root/'build-progress.json').write_text(json.dumps(rows,indent=2));assert proc.returncode==0
symbols=S.check_output(['nm','-D',str(root/'neural-quality.so')],text=True)
assert all(' T rattle_'+s+'\n' in symbols for s in ('quality_three','wins_three','admit_candidate','admit_baseline','objective_valid','objective_score','pick_rank','diagnose','roofline_floor_ns'))
print('QUALITY_DSO',h(root/'neural-quality.so'),flush=True)
