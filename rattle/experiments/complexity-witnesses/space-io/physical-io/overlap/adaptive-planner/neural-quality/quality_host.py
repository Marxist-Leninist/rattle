#!/usr/bin/env python3
"""Conservative host evidence gate and measured objective selection. No deployment."""
import ctypes as C, hashlib, json, pathlib as P, re, time
from decimal import Decimal, ROUND_FLOOR, ROUND_CEILING
MAXU=2**64-1
MAX_BPB=20_000_000
MAX_TOL=100_000
TTL=3600
TRACKS=('equal_tokens','equal_wall')
def require(x,msg):
 if not x:raise ValueError(msg)
def u64(x):
 require(type(x) is int and 0<=x<=MAXU,'invalid u64');return x
def positive(x):require(u64(x)>0,'nonpositive measurement');return x
def digest(x):
 require(type(x) is str and re.fullmatch('[0-9a-f]{64}',x) is not None,'invalid digest');return x
def canon(x):return json.dumps(x,sort_keys=True,separators=(',',':')).encode()
def sha(b):return hashlib.sha256(b).hexdigest()
def filehash(p):
 d=hashlib.sha256()
 with P.Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1024**2),b''):d.update(b)
 return d.hexdigest()
def decimal_bpb(x,rounding):
 # Exact decimal string: no binary floating rounding ambiguity.
 require(type(x) is str and re.fullmatch(r'(0|[1-9][0-9]*)(\.[0-9]{1,12})?',x) and len(x)<=24,'invalid bpb decimal')
 d=Decimal(x);require(0<=d<=20,'bpb outside policy range')
 return int((d*1_000_000).to_integral_value(rounding=rounding))
def values(row,name):
 a=row[name];require(type(a) is list and 3<=len(a)<=32,'missing repeated measurement')
 return [positive(x) for x in a]
def sealed(body):return {'body':body,'sha256':sha(canon(body))}
def validate_workload(w):
 require(set(w)=={'model_config_sha256','trainer_protocol_sha256','train_manifest_sha256','heldout_manifest_sha256','seed_init_sha256','precision','token_budget','wall_budget_ns','hardware_profile_sha256'},'invalid workload fields')
 for k in ('model_config_sha256','trainer_protocol_sha256','train_manifest_sha256','heldout_manifest_sha256','hardware_profile_sha256'):digest(w[k])
 require(w['train_manifest_sha256']!=w['heldout_manifest_sha256'],'same train and heldout manifest')
 require(type(w['precision']) is str and 0<len(w['precision'])<=30,'missing precision')
 positive(w['token_budget']);positive(w['wall_budget_ns'])
 seeds=w['seed_init_sha256'];require(type(seeds) is dict and len(seeds)==3 and all(re.fullmatch('0|[1-9][0-9]*',s) and int(s)<=MAXU for s in seeds),'exactly three distinct pinned seeds required')
 for h in seeds.values():digest(h)
 return sorted(seeds,key=int)
def validate_parity(p):
 # Exact reference parity is the default and only admitted kind in this
 # version. This is parity to the candidate optimizer's OWN reference, not
 # another algorithm's weights. Receipt digest must be locally trusted.
 require(set(p)=={'kind','reference_sha256','native_sha256','receipt_sha256','passed'} and p['kind']=='exact' and p['passed'] is True,'missing exact independent candidate reference parity')
 require(digest(p['reference_sha256'])==digest(p['native_sha256']),'candidate reference parity mismatch')
 digest(p['receipt_sha256'])
def receipt_bytes(v):
 if isinstance(v,bytes):return v
 return P.Path(v).read_bytes()
def verify_receipts(rec,receipt_pair,workload_hash):
 trace=rec.get('instruction_trace')
 require(type(receipt_pair) in (tuple,list) and len(receipt_pair)==(3 if trace is not None else 2),'missing local measurement/parity/trace receipts')
 measurement,parity=map(receipt_bytes,receipt_pair[:2])
 require(sha(measurement)==rec['measurement_receipt_sha256'] and sha(parity)==rec['parity']['receipt_sha256'],'local receipt digest mismatch')
 mv=json.loads(measurement);pv=json.loads(parity)
 expect={k:v for k,v in rec.items() if k not in ('measurement_receipt_sha256','parity')}
 require(mv==expect,'measurement receipt does not match candidate and workload')
 pe={k:v for k,v in rec['parity'].items() if k!='receipt_sha256'}
 pe.update({'id':rec['id'],'workload_sha256':workload_hash,'implementation_sha256':rec['implementation_sha256'],'optimizer_config_sha256':rec['optimizer_config_sha256']})
 require(pv==pe,'parity receipt not bound to candidate implementation/config/workload')
 if trace is not None:
  tb=receipt_bytes(receipt_pair[2]);require(sha(tb)==trace['receipt_sha256'],'trace receipt digest mismatch')
  te={k:v for k,v in trace.items() if k!='receipt_sha256'}
  te.update({'id':rec['id'],'workload_sha256':workload_hash,'implementation_sha256':rec['implementation_sha256'],'optimizer_config_sha256':rec['optimizer_config_sha256']})
  require(json.loads(tb)==te,'trace receipt does not bind implementation/config/workload')
def validate_trace(trace):
 if trace is None:return None
 require(set(trace)=={'kind','region_sha256','fixture_sha256','elements','counts','exact_output_check','receipt_sha256'},'invalid dynamic trace fields')
 require(trace['kind'] in ('ptrace-user-space-dynamic','hardware-retired-instructions'),'not an observed instruction count')
 for q in ('region_sha256','fixture_sha256','receipt_sha256'):digest(trace[q])
 require(trace['exact_output_check'] is True,'trace output not checked')
 elements=positive(trace['elements']);counts=trace['counts'];require(type(counts) is list and 3<=len(counts)<=32,'instruction repeats missing')
 counts=[positive(x) for x in counts]
 return dict(kind=trace['kind'],region_sha256=trace['region_sha256'],fixture_sha256=trace['fixture_sha256'],elements=elements,
             min_count=min(counts),max_count=max(counts),instructions_per_element={'numerator':max(counts),'denominator':elements})
def trace_match(a,b):
 return a is not None and b is not None and all(a[k]==b[k] for k in ('kind','region_sha256','fixture_sha256','elements'))
def validate_record(rec,w,workload_hash,seeds,now,receipt_pair):
 require(type(rec['id']) is str and 0<len(rec['id'])<=64,'bad candidate name')
 require(rec['workload_sha256']==workload_hash,'candidate workload changed')
 digest(rec['implementation_sha256']);digest(rec['optimizer_config_sha256']);digest(rec['measurement_receipt_sha256'])
 require(0<=now-u64(rec['measured_unix'])<=TTL,'stale or future measurement')
 validate_parity(rec['parity']);verify_receipts(rec,receipt_pair,workload_hash)
 positive(rec['payload_bytes'])
 tracks=rec['tracks'];require(set(tracks)==set(TRACKS),'both matched tracks required')
 out={}
 for name in TRACKS:
  track=tracks[name];require(type(track) is list and len(track)==3,'paired seeds missing')
  keyed={str(row['seed']):row for row in track}
  require(set(keyed)==set(seeds) and len(keyed)==len(track),'seed mismatch or duplicate')
  norm=[]
  for seed in seeds:
   row=keyed[seed]
   require(type(row['seed']) is int and row['init_sha256']==w['seed_init_sha256'][seed],'initialization mismatch')
   require(row['heldout_manifest_sha256']==w['heldout_manifest_sha256'],'heldout mismatch')
   require(row['workload_sha256']==workload_hash,'per-seed workload mismatch')
   elapsed=values(row,'elapsed_ns');peak=values(row,'peak_bytes')
   bpbs=row['heldout_bpb'];require(type(bpbs) is list and len(bpbs)==len(elapsed)==len(peak),'repetition counts differ')
   floors=[decimal_bpb(x,ROUND_FLOOR) for x in bpbs];ceils=[decimal_bpb(x,ROUND_CEILING) for x in bpbs]
   if name=='equal_tokens':require(row['tokens']==w['token_budget'],'equal-token budget mismatch')
   else:
    target=w['wall_budget_ns'];require(row['budget_ns']==target,'equal-wall budget mismatch')
    require(all(abs(t-target)<=max(1_000_000,target//20) for t in elapsed),'equal-wall elapsed outside 5%/1ms allowance')
   norm.append({'seed':seed,'lower_bpb':min(floors),'upper_bpb':max(ceils),'min_ns':min(elapsed),'max_ns':max(elapsed),'min_peak':min(peak),'max_peak':max(peak)})
  out[name]=norm
 return {'id':rec['id'],'tracks':out,'payload_bytes':rec['payload_bytes'],
   'quality_score':max(x['upper_bpb'] for rows in out.values() for x in rows),
   'ns_score':max(x['max_ns'] for x in out['equal_tokens']),'peak_score':max(x['max_peak'] for rows in out.values() for x in rows),'instruction_trace':validate_trace(rec.get('instruction_trace'))}
def load_profile(envelope,expected_workload_sha,expected_hardware_sha,receipts,now=None):
 now=int(time.time()) if now is None else u64(now)
 require(type(envelope) is dict and set(envelope)=={'body','sha256'},'bad envelope')
 body=envelope['body'];require(sha(canon(body))==digest(envelope['sha256']),'profile integrity failed')
 require(body['schema']=='neural-optimizer-quality-v1','unknown profile schema')
 w=body['workload'];seeds=validate_workload(w);wh=sha(canon(w))
 require(wh==digest(expected_workload_sha)==body['workload_sha256'],'pinned workload changed')
 require(w['hardware_profile_sha256']==digest(expected_hardware_sha),'hardware profile changed')
 require(0<=now-u64(body['measured_unix'])<=TTL,'profile stale/future')
 r=body['records'];require(type(r) is list and 1<=len(r)<=4,'bounded at most 4 candidates')
 ids=[x['id'] for x in r];require(len(set(ids))==len(ids) and ids[0]==body['baseline_id'],'baseline must be first and unique')
 records=[];refused=[]
 for i,x in enumerate(r):
  try:records.append(validate_record(x,w,wh,seeds,now,receipts.get(x['id'])))
  except (ValueError,KeyError,OSError,TypeError) as err:
   if i==0:raise ValueError('baseline evidence invalid: '+str(err)) from err
   refused.append({'id':x['id'],'reason':str(err)})
 return records,refused
class Reference:
 """Independent arithmetic oracle for tests only; never a native fallback."""
 @staticmethod
 def quality_three(*xs):
  *pairs,tol=xs
  return int(tol<=MAX_TOL and all(b<=MAX_BPB and c<=MAX_BPB and c<=b+tol for b,c in zip(pairs[::2],pairs[1::2])))
 @staticmethod
 def wins_three(*xs):
  return int(all(m>0 and c+m<=b for b,c,m in zip(xs[::3],xs[1::3],xs[2::3])))
 @staticmethod
 def admit_candidate(pinned,parity,fresh,seeds,tokens,wall,qgain,sgain,mgain,payload,peak,ns,budget,reserve):
  return int(pinned and parity and fresh and seeds==3 and tokens and wall and (qgain or sgain or mgain) and payload>0 and peak>0 and ns>0 and max(payload,peak)+reserve<=budget)
 @staticmethod
 def admit_baseline(pinned,parity,fresh,seeds,payload,peak,ns,budget,reserve):
  return int(pinned and parity and fresh and seeds==3 and payload>0 and peak>0 and ns>0 and max(payload,peak)+reserve<=budget)
 @staticmethod
 def objective_valid(mode):return int(1<=mode<=4)
 @staticmethod
 def objective_score(mode,q,ns,peak,instructions):return [0,q,ns,peak,instructions][mode] if 1<=mode<=4 else 0
 @staticmethod
 def pick_rank(*args):
  opts=[(t,p,i) for i,(e,t,p) in enumerate(zip(args[::3],args[1::3],args[2::3])) if e]
  return min(opts)[2]+1 if opts else 0
 @staticmethod
 def diagnose(separate,wall,kernel,movement,alloc,storage):
  if not separate or wall==0 or kernel+movement+alloc+storage>wall:return 0
  for tag,t in ((4,storage),(3,alloc),(2,movement),(1,kernel)):
   if 2*t>=wall:return tag
  return 5
 @staticmethod
 def roofline_floor_ns(bytes,bandwidth_bps):
  return bytes*1_000_000_000//bandwidth_bps if 0<bytes<=2**32-1 and bandwidth_bps>0 else 0
class Native:
 """Explicit trusted native shared object; no Python fallback on mismatch."""
 def __init__(self,path,expected_sha):
  require(filehash(path)==digest(expected_sha),'unqualified native policy SHA')
  lib=C.CDLL(str(P.Path(path).resolve()))
  for n,k in [('quality_three',7),('wins_three',9),('admit_candidate',14),('admit_baseline',9),('objective_valid',1),('objective_score',5),('pick_rank',12),('diagnose',6),('roofline_floor_ns',2)]:
   f=getattr(lib,'rattle_'+n);f.argtypes=[C.c_uint64]*k;f.restype=C.c_uint64;setattr(self,n,f)
def choose(records,policy,budget,reserve,available,objective=1,tol=0,quality_margin=1000,speed_ppm=30000,memory_margin=4096):
 for x in (budget,reserve,available,objective,tol,quality_margin,speed_ppm,memory_margin):u64(x)
 require(reserve>=3*1024**2 and tol<=MAX_TOL and quality_margin>0 and 0<speed_ppm<=1_000_000 and memory_margin>0,'unsafe policy bounds')
 require(policy.objective_valid(objective)==1,'unknown objective')
 budget=min(budget,available);baseline=records[0];audit=[]
 if objective==4:require(baseline['instruction_trace'] is not None,'baseline comparable instruction trace missing')
 def checked(name,args):
  result=getattr(policy,name)(*args);oracle=getattr(Reference,name)(*args)
  require(result==oracle,'native policy disagrees with independent oracle: '+name)
  return result
 for i,c in enumerate(records):
  if i==0:
   ok=checked('admit_baseline',(1,1,1,3,c['payload_bytes'],c['peak_score'],c['ns_score'],budget,reserve))
   flags={'baseline':True,'eligible':bool(ok)}
  else:
   quality=[];qg=[];sg=[];mg=[]
   for track in TRACKS:
    pairs=list(zip(baseline['tracks'][track],c['tracks'][track]))
    args=[v for b,x in pairs for v in (b['lower_bpb'],x['upper_bpb'])]
    quality.append(checked('quality_three',(*args,tol)))
    qargs=[v for b,x in pairs for v in (b['lower_bpb'],x['upper_bpb'],quality_margin)]
    qg.append(checked('wins_three',qargs))
    margs=[v for b,x in pairs for v in (b['min_peak'],x['max_peak'],memory_margin)]
    mg.append(checked('wins_three',margs))
    if track=='equal_tokens':
     sargs=[v for b,x in pairs for v in (b['min_ns'],x['max_ns'],max(1,(b['min_ns']*speed_ppm+999999)//1000000))]
     sg.append(checked('wins_three',sargs))
   q,s,m=int(all(qg)),int(all(sg)),int(all(mg))
   ok=checked('admit_candidate',(1,1,1,3,*quality,q,s,m,c['payload_bytes'],c['peak_score'],c['ns_score'],budget,reserve))
   flags={'baseline':False,'quality_tracks_ok':list(map(bool,quality)),'repeatable_quality_gain':bool(q),'repeatable_speed_gain':bool(s),'repeatable_memory_gain':bool(m),'eligible':bool(ok)}
  trace=c['instruction_trace'];comparable=trace_match(baseline['instruction_trace'],trace)
  if objective==4 and not comparable:flags['eligible']=False
  ins=trace['max_count'] if comparable else 0
  score=checked('objective_score',(objective,c['quality_score'],c['ns_score'],c['peak_score'],ins))
  audit.append(dict(flags,id=c['id'],objective_score=score,payload_bytes=c['payload_bytes'],peak_bytes=c['peak_score'],quality_score_micro_bpb=c['quality_score'],elapsed_score_ns=c['ns_score'],instruction_trace=trace if comparable else None,instruction_comparable=comparable))
 # Pareto report uses separate raw quantities, never a weighted mixed unit.
 # If all eligible records have comparable trace, include count as fourth
 # dimension; otherwise report 3-dimensional Pareto and unknown counts.
 qualified=[x for x in audit if x['eligible']]
 with_inst=bool(qualified) and all(x['instruction_comparable'] for x in qualified)
 def dimensions(x):
  a=(x['quality_score_micro_bpb'],x['elapsed_score_ns'],x['peak_bytes'])
  return a+(x['instruction_trace']['max_count'],) if with_inst else a
 for x in audit:
  x['pareto_dominated']=x['eligible'] and any(y is not x and all(a<=b for a,b in zip(dimensions(y),dimensions(x))) and any(a<b for a,b in zip(dimensions(y),dimensions(x))) for y in qualified)
 args=[v for x in audit for v in (int(x['eligible']),x['objective_score'],x['payload_bytes'])]
 for _ in range(4-len(audit)):args.extend((0,0,0))
 pick=checked('pick_rank',args)
 return {'chosen':None if pick==0 else audit[pick-1]['id'],'objective':{1:'worst observed heldout upper micro-bpb',2:'worst repeated equal-token elapsed ns',3:'maximum measured process peak bytes',4:'maximum comparable dynamic instruction count'}[objective],
  'budget_bytes':budget,'reserve_bytes':reserve,'tolerance_micro_bpb':tol,'audit':audit,'pareto_includes_instruction_count':with_inst,'scope':'Conservative observed paired gates; not a statistical guarantee of convergence, future peak, or wall-time.'}
