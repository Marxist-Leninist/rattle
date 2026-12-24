#!/usr/bin/env python3
"""Bounded local calibration/selection; never deploys or changes production."""
import argparse, ctypes as C, hashlib,json,os,pathlib as P,platform,statistics as S,subprocess,time
U64MAX=2**64-1
MIB=1024**2
INPUT_BYTES=4*MIB
OUTPUT_BYTES=16*MIB
ALIGNMENT=4096
DSO_SHA='39249576a759c18c199c214d7049250768f4eca4e475a1061b739d0ea330ca00'
SCHEMA='rattle-bf16-direct-profile-v1'
TTL=3600
def canonical(v):return json.dumps(v,sort_keys=True,separators=(',',':')).encode()
def sha(b):return hashlib.sha256(b).hexdigest()
def filehash(p):
 h=hashlib.sha256()
 with P.Path(p).open('rb') as f:
  for b in iter(lambda:f.read(MIB),b''):h.update(b)
 return h.hexdigest()
def require(v,msg):
 if not v:raise ValueError(msg)
def u64(n):require(type(n) is int and 0<=n<=U64MAX,'invalid u64');return n
def mem_available():
 return u64(int(next(s.split()[1] for s in P.Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:')))*1024)
def identity(target,lib):
 target=P.Path(target).resolve();s=target.stat();dev=f'{os.major(s.st_dev)}:{os.minor(s.st_dev)}'
 # Identify filesystem/mount options from the actual target's device.
 rows=[line.split() for line in P.Path('/proc/self/mountinfo').read_text().splitlines()]
 candidates=[]
 for r in rows:
  if r[2]!=dev:continue
  mount=P.Path(r[4].replace('\\040',' ')).resolve()
  if mount==target or mount in target.parents:candidates.append((len(str(mount)),r))
 require(candidates,'mount identity missing')
 _,r=max(candidates,key=lambda x:x[0]);k=r.index('-')
 cpu=P.Path('/proc/cpuinfo').read_text().split('\n\n')[0]
 cpu_fields={line.split(':',1)[0].strip():line.split(':',1)[1].strip() for line in cpu.splitlines() if ':' in line}
 require(platform.machine()=='x86_64','unqualified architecture')
 require(filehash(lib)==DSO_SHA,'unknown sign-kernel digest')
 vfs=os.statvfs(target)
 return {'arch':platform.machine(),'kernel':platform.release(),'cpu_model':cpu_fields.get('model name','unknown'),'cpu_flags_sha256':sha(cpu_fields.get('flags','').encode()),
  'affinity':sorted(os.sched_getaffinity(0)),'device':dev,'mount_id':r[0],'fs':r[k+1],'mount_options':r[5],
  'fs_options':r[k+3],'filesystem_block_bytes':vfs.f_bsize,'filesystem_fragment_bytes':vfs.f_frsize,'direct_alignment':ALIGNMENT,'dtype':'bf16','input_bytes':INPUT_BYTES,'output_bytes':OUTPUT_BYTES,
  'stride':4,'input_format':'packed-nibble sign4','kernel_sha256':DSO_SHA}
def check_result(path,kind):
 r=json.loads(P.Path(path).read_text());require(r.get('kind')==kind and r.get('direct') is True,'wrong result kind/mode')
 require(r.get('rattle_dso_sha256')==DSO_SHA and r.get('repeats')==3,'wrong kernel/repeats')
 rows=r['rows'];require(len(rows)==12,'missing samples')
 for x in rows:
  require(x['exact'] is True and x['input_bytes']==INPUT_BYTES and x['output_bytes']==OUTPUT_BYTES,'parity/shape mismatch')
  require(x['direct'] is True and x['read_bytes']>=INPUT_BYTES and x['write_bytes']>=OUTPUT_BYTES,'wrong I/O')
  require(x['cancelled_write_bytes']==0 and x['elapsed_ns']>0 and x['vmhwm_kib']>0,'incomplete timing')
  require(x['chunk_kib'] in (64,256,1024,4096) and x['buffer_capacity_bytes']==5*x['chunk_kib']*1024,'wrong payload')
 cs=[]
 for k in (64,256,1024,4096):
  a=[x for x in rows if x['chunk_kib']==k]
  require(len(a)==3 and {x['rep'] for x in a}=={0,1,2},'missing block calibration')
  require(all(x['mode']==('materialized' if k==4096 else 'streamed') for x in a),'mode mismatch')
  cs.append({'id':f'sync-{k}KiB','workers':1,'block_bytes':k*1024,'payload_bytes':k*1024*5,
    'peak_bytes':max(x['vmhwm_kib'] for x in a)*1024,'median_ns':int(S.median(x['elapsed_ns'] for x in a))})
 require(len(r['input_sha256'])==64 and len(r['output_sha256'])==64,'missing digest')
 return r,cs
def check_pipeline(path,base):
 p=json.loads(P.Path(path).read_text())
 require(p.get('rattle_dso_sha256')==DSO_SHA and p.get('input_sha256')==base['input_sha256'] and p.get('output_sha256')==base['output_sha256'],'pipeline identity mismatch')
 rows=p['rows'];require(len(rows)==6 and all(x['exact'] is True for x in rows),'pipeline parity missing')
 require(all(x['buffer_capacity_bytes']==1310720 and x['input_bytes']==INPUT_BYTES and x['output_bytes']==OUTPUT_BYTES and x['read_bytes']>=INPUT_BYTES and x['write_bytes']>=OUTPUT_BYTES and x['cancelled_write_bytes']==0 for x in rows),'pipeline extent/traffic mismatch')
 one=[next(x for x in rows if x['workers']==1 and x['rep']==i) for i in range(3)]
 two=[next(x for x in rows if x['workers']==2 and x['rep']==i) for i in range(3)]
 require(all(x['block_bytes']==262144 for x in one) and all(x['block_bytes']==131072 for x in two),'pipeline block mismatch')
 deltas=[v['elapsed_ns']-u['elapsed_ns'] for u,v in zip(one,two)]
 require(deltas==p['paired_two_minus_one_ns'],'pipeline receipt mismatch')
 # Keep known-good synchronous policy unless a paired hybrid improvement
 # clears a conservative 3% threshold and >=2/3 wins.
 wins=sum(x<0 for x in deltas);base_ns=int(S.median(x['elapsed_ns'] for x in one))
 admit=wins>=2 and -100*S.median(deltas)>=3*base_ns
 candidate={'id':'hybrid-2x128KiB','workers':2,'block_bytes':131072,'payload_bytes':1310720,
  'peak_bytes':max(x['vmhwm_kib'] for x in two)*1024,'median_ns':int(S.median(x['elapsed_ns'] for x in two))}
 return admit,candidate,{'paired_wins':wins,'paired_delta_ns':deltas,'admitted':admit}
def profile_body(target,lib,sweep,pipeline=None,origin='observed-local-receipt'):
 base,cs=check_result(sweep,'bf16')
 source={'sweep_sha256':filehash(sweep)};hybrid={'admitted':False,'reason':'not measured'}
 if pipeline:
  admit,c,hybrid=check_pipeline(pipeline,base);source['pipeline_sha256']=filehash(pipeline)
  if admit:cs.append(c)
 return {'schema':SCHEMA,'identity':identity(target,lib),'origin':origin,'calibrated_unix':int(P.Path(sweep).stat().st_mtime),
  'load_at_binding_milli':round(os.getloadavg()[0]*1000),'source':source,'fixture':{'input_sha256':base['input_sha256'],'output_sha256':base['output_sha256']},'candidates':cs,'hybrid_policy':hybrid}
def seal(body):return {'body':body,'sha256':sha(canonical(body))}
def save_new(path,value):
 with P.Path(path).open('x',encoding='utf8') as f:json.dump(value,f,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
def load_checked(profile,target,lib,sweep,pipeline):
 envelope=json.loads(P.Path(profile).read_text());body=envelope['body']
 require(envelope['sha256']==sha(canonical(body)),'profile integrity failed')
 require(body['schema']==SCHEMA and body['identity']==identity(target,lib),'hardware/workload changed: calibration required')
 now=int(time.time());stamp=body['calibrated_unix'];require(0<=now-stamp<=TTL,'stale profile: calibration required')
 current=profile_body(target,lib,sweep,pipeline,body['origin'])
 old=u64(body['load_at_binding_milli']);new=current['load_at_binding_milli']
 require(abs(old-new)<=max(3000,old//2),'material load change: calibration required')
 current['load_at_binding_milli']=old
 require(body==current,'receipt/profile changed: calibration required')
 return body
class Native:
 def __init__(self,path,expected_sha):
  require(len(expected_sha)==64 and filehash(path)==expected_sha,'unqualified planner library digest')
  self.lib=C.CDLL(str(P.Path(path).resolve()))
  for n,k in [('eligible',6),('layout',3),('payload',2),('pick4',12),('classify',5)]:
   f=getattr(self.lib,'rattle_'+n);f.argtypes=[C.c_uint64]*k;f.restype=C.c_uint64;setattr(self,n,f)
def select(profile,native,budget,reserve,available_override=None):
 budget=u64(budget);reserve=u64(reserve);require(reserve>=3*MIB,'reserve below 3MiB policy')
 available=mem_available() if available_override is None else u64(available_override)
 budget=min(budget,available)
 cs=profile['candidates'];require(0<len(cs)<=5,'unsupported candidates')
 checked=[]
 for x in cs:
  b=u64(x['block_bytes']);workers=u64(x['workers']);payload=u64(x['payload_bytes']);peak=u64(x['peak_bytes']);ns=u64(x['median_ns'])
  require(workers in (1,2) and native.layout(INPUT_BYTES,b,ALIGNMENT)==1,'invalid layout')
  require(native.payload(b,4)*workers==payload,'payload mismatch')
  e=native.eligible(1,payload,peak,ns,budget,reserve)
  require(e in (0,1),'invalid API')
  # Independent host arithmetic check; never silently fall back.
  expected=int(payload>0 and peak>0 and ns>0 and reserve<=budget and max(payload,peak)<=budget-reserve)
  require(e==expected,'native eligibility mismatch')
  checked.append((e,ns,payload,x))
 def pick(xs):
  args=[]
  for e,t,p,_ in xs:args.extend((e,t,p))
  for _ in range(4-len(xs)):args.extend((0,0,0))
  k=native.pick4(*args);require(0<=k<=len(xs),'native index invalid')
  ref=[(q[1],q[2],i) for i,q in enumerate(xs) if q[0]]
  expect=min(ref)[2]+1 if ref else 0
  require(k==expect,'native argmin differs from independent reference')
  return xs[k-1] if k else None
 first=pick(checked[:4])
 if len(checked)==5:first=pick(([first] if first is not None else [])+checked[4:])
 return {'chosen':None if first is None else first[3],'budget_bytes':budget,'reserve_bytes':reserve,'candidate_eligible':[bool(x[0]) for x in checked],
  'scope':'Measured candidate ranking under exact payload/peak+reserve budgets; no guarantee of actual future RSS or elapsed time.'}
def calibrate(physical_dir,work,target,lib,profile_out,max_scratch_bytes,include_hybrid=False):
 # Explicit nonproduction calibration on the selected actual target only.
 # Requires separately approved scratch cap; never runs in normal select path.
 physical_dir=P.Path(physical_dir).resolve();work=P.Path(work).resolve();target=P.Path(target).resolve()
 require(work.parent.exists() and work.parent.stat().st_dev==target.stat().st_dev,'scratch on different device')
 require(mem_available()>=8*1024*MIB,'insufficient available RAM')
 import shutil
 require(shutil.disk_usage(work.parent).free>=2*1024*MIB,'insufficient scratch')
 expected=(400 if not include_hybrid else 512)*MIB
 require(u64(max_scratch_bytes)>=expected,'explicit bounded calibration scratch allowance required')
 before=identity(target,lib)
 pins={'bench_bf16.py':'58f976e00908ebffafaf5ceb1566f07789ba1121d697a30d3c392efaf0cc8597','bench_sweep.py':'73fcdbb05125df4793dc6d6127ef914b3a137fd56c996645a44318eb7a2bf539','physical_bf16':'7be7217c4fc6b317642b03c8e5647c452fb852c2c80b170dc7f42e1b1154183d','physical_bf16_sweep':'9cee66e5f248b7bc35f261e90de6337315ea0088a34cc4b84a73b05dffe501a3'}
 if include_hybrid:pins.update({'overlap/bench_pipeline.py':'c829a502b5922d9a7f7737c6a43c3e455efa272478c9b94eda24791de0bcac25','overlap/physical_bf16_pipeline':'e1fb28019bd02c0dda88175e47356bf3654baf1770ee3b63ad1a745fd3077401'})
 for name,digest in pins.items():require(filehash(physical_dir/name)==digest,'unqualified calibration executable/source')
 work.mkdir(mode=0o700)
 def execute(script,*args):subprocess.run(['python3',str(script),*map(str,args)],timeout=150,check=True,cwd=script.parent)
 base=work/'baseline';sweep=work/'sweep';pipe=None
 execute(physical_dir/'bench_bf16.py',base,lib)
 execute(physical_dir/'bench_sweep.py','bf16',base,sweep,lib)
 if include_hybrid:
  pipe=work/'pipeline';execute(physical_dir/'overlap'/'bench_pipeline.py',base,pipe,lib)
 require(before==identity(target,lib),'hardware identity changed during calibration')
 body=profile_body(target,lib,sweep/'RESULT.json',None if pipe is None else pipe/'RESULT.json','locally-observed-calibration')
 save_new(profile_out,seal(body));return profile_out,sweep/'RESULT.json',None if pipe is None else pipe/'RESULT.json'

def cli():
 ap=argparse.ArgumentParser()
 ap.add_argument('--target',required=True);ap.add_argument('--sign-dso',required=True)
 sp=ap.add_subparsers(dest='cmd',required=True)
 p=sp.add_parser('bind-local');p.add_argument('--sweep',required=True);p.add_argument('--pipeline');p.add_argument('--profile',required=True)
 p=sp.add_parser('choose');p.add_argument('--sweep',required=True);p.add_argument('--pipeline');p.add_argument('--profile',required=True)
 p.add_argument('--planner-dso',required=True);p.add_argument('--planner-sha256',required=True);p.add_argument('--budget-bytes',required=True,type=int);p.add_argument('--reserve-bytes',required=True,type=int)
 p.add_argument('--authorize-calibration',action='store_true');p.add_argument('--physical-dir');p.add_argument('--new-work');p.add_argument('--new-profile');p.add_argument('--scratch-cap-bytes',type=int,default=0);p.add_argument('--calibrate-hybrid',action='store_true')
 p=sp.add_parser('calibrate');p.add_argument('--physical-dir',required=True);p.add_argument('--new-work',required=True);p.add_argument('--new-profile',required=True);p.add_argument('--scratch-cap-bytes',type=int,required=True);p.add_argument('--calibrate-hybrid',action='store_true')
 args=ap.parse_args()
 try:
  if args.cmd=='bind-local':
   # Caller explicitly identifies prior locally observed calibration files.
   # This cannot retrospectively prove hardware fingerprint during the runs.
   body=profile_body(args.target,args.sign_dso,args.sweep,args.pipeline)
   require(P.Path(args.sweep).stat().st_dev==P.Path(args.target).stat().st_dev,'prior result on different device')
   require(0<=int(time.time())-body['calibrated_unix']<=TTL,'stale calibration')
   save_new(args.profile,seal(body));print(json.dumps({'status':'bound-local-receipt','profile_sha256':sha(canonical(body)),'hybrid_policy':body['hybrid_policy']}));return
  if args.cmd=='calibrate':
   a,b,c=calibrate(args.physical_dir,args.new_work,args.target,args.sign_dso,args.new_profile,args.scratch_cap_bytes,args.calibrate_hybrid)
   print(json.dumps({'status':'calibrated','profile':str(a),'sweep':str(b),'pipeline':None if c is None else str(c)}));return
  try:body=load_checked(args.profile,args.target,args.sign_dso,args.sweep,args.pipeline)
  except (ValueError,KeyError,FileNotFoundError) as error:
   if not args.authorize_calibration:raise
   require(args.physical_dir and args.new_work and args.new_profile,'fresh calibration paths required')
   a,b,c=calibrate(args.physical_dir,args.new_work,args.target,args.sign_dso,args.new_profile,args.scratch_cap_bytes,args.calibrate_hybrid)
   body=load_checked(a,args.target,args.sign_dso,b,c)
  result=select(body,Native(args.planner_dso,args.planner_sha256),args.budget_bytes,args.reserve_bytes)
  print(json.dumps(result));return
 except (ValueError,KeyError,FileNotFoundError,OSError) as e:
  print(json.dumps({'status':'refused','reason':str(e)}));raise SystemExit(2)
if __name__=='__main__':cli()
