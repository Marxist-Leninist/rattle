#!/usr/bin/env python3
"""Synthetic controls only; no actual optimizer benchmark or native claim."""
import copy,json,sys
import quality_host as Q
NOW=1798100000
def h(s):return Q.sha(s.encode())
w={'model_config_sha256':h('architecture'),'trainer_protocol_sha256':h('trainer'),'train_manifest_sha256':h('train'),
 'heldout_manifest_sha256':h('test'),'seed_init_sha256':{str(i):h('init'+str(i)) for i in (1,2,3)},'precision':'fp32',
 'token_budget':1000,'wall_budget_ns':1_000_000_000,'hardware_profile_sha256':h('synthetic-hw')}
WH=Q.sha(Q.canon(w))
def record(id,bpb='4.000000',elapsed=100_000_000,peak=10*Q.u64(1024**2),payload=4*1024**2):
 rows={}
 for track in Q.TRACKS:
  rows[track]=[{'seed':i,'init_sha256':w['seed_init_sha256'][str(i)],'heldout_manifest_sha256':w['heldout_manifest_sha256'],
  'workload_sha256':WH,'tokens':w['token_budget'] if track=='equal_tokens' else 1000,'budget_ns':w['wall_budget_ns'],
  'elapsed_ns':[elapsed]*3 if track=='equal_tokens' else [w['wall_budget_ns']]*3,'peak_bytes':[peak]*3,'heldout_bpb':[bpb]*3} for i in (1,2,3)]
 return {'id':id,'workload_sha256':WH,'implementation_sha256':h('implementation-'+id),'optimizer_config_sha256':h('config-'+id),
  'measured_unix':NOW,'payload_bytes':payload,'tracks':rows,'parity':{'kind':'exact','reference_sha256':h('output-'+id),'native_sha256':h('output-'+id),'passed':True}}
def seal_records(records):
 receipts={};rs=[]
 for rr in records:
  r=copy.deepcopy(rr)
  pv={k:v for k,v in r['parity'].items() if k!='receipt_sha256'}
  pv.update(id=r['id'],workload_sha256=WH,implementation_sha256=r['implementation_sha256'],optimizer_config_sha256=r['optimizer_config_sha256'])
  tb=None
  if r.get('instruction_trace') is not None:
   t=r['instruction_trace'];te={k:v for k,v in t.items() if k!='receipt_sha256'}
   te.update(id=r['id'],workload_sha256=WH,implementation_sha256=r['implementation_sha256'],optimizer_config_sha256=r['optimizer_config_sha256'])
   tb=Q.canon(te);t['receipt_sha256']=Q.sha(tb)
  mb=Q.canon({k:v for k,v in r.items() if k not in ('measurement_receipt_sha256','parity')});pb=Q.canon(pv)
  r['measurement_receipt_sha256']=Q.sha(mb);r['parity']['receipt_sha256']=Q.sha(pb);receipts[r['id']]=(mb,pb) if tb is None else (mb,pb,tb);rs.append(r)
 return Q.sealed({'schema':'neural-optimizer-quality-v1','workload_sha256':WH,'workload':copy.deepcopy(w),'measured_unix':NOW,'baseline_id':rs[0]['id'],'records':rs}),receipts
def run(rs,mode=1,tol=0,policy=Q.Reference(),mut=None):
 env,rec=seal_records(rs)
 if mut:mut(env,rec)
 loaded,rejected=Q.load_profile(env,WH,w['hardware_profile_sha256'],rec,now=NOW)
 result=Q.choose(loaded,policy,32*1024**2,3*1024**2,32*1024**2,objective=mode,tol=tol)
 result['rejected']=rejected;return result
def main(policy):
 b=record('baseline');cases=[]
 def accept(label,r,want):
  assert r['chosen']==want,(label,r)
  cases.append({'label':label,'chosen':r['chosen'],'rejected':len(r['rejected']),'audit':r['audit']})
 accept('no repeatable gain',run([b,record('same')],policy=policy),'baseline')
 accept('repeatable faster exact quality',run([b,record('fast',elapsed=80_000_000)],mode=2,policy=policy),'fast')
 bad=record('fast-regressed',elapsed=70_000_000);bad['tracks']['equal_wall'][2]['heldout_bpb']=['4.000001']*3
 accept('reject one heldout seed regression',run([b,bad],mode=2,policy=policy),'baseline')
 m=record('smaller-state',elapsed=150_000_000,peak=7*1024**2,payload=3*1024**2)
 accept('memory objective may select slower but quality-matched candidate',run([b,m],mode=3,policy=policy),'smaller-state')
 accept('speed objective keeps baseline if smaller slower',run([b,m],mode=2,policy=policy),'baseline')
 accept('quality objective chooses repeated improvement',run([b,record('improved',bpb='3.980000')],policy=policy),'improved')
 x=record('one-noisy-repeat',elapsed=80_000_000);x['tracks']['equal_tokens'][1]['elapsed_ns'][2]=101_000_000
 accept('speed must win every paired seed and bound',run([b,x],mode=2,policy=policy),'baseline')
 x=record('precision-rounded',bpb='4.000000000001',elapsed=70_000_000)
 accept('outward micro rounding refuses one-unit regression',run([b,x],mode=2,policy=policy),'baseline')
 accept('only explicit tolerance permits one-unit observed regression',run([b,x],mode=2,tol=1,policy=policy),'precision-rounded')
 x=record('wrong-seed');x['tracks']['equal_wall'][0]['init_sha256']=h('wrong')
 r=run([b,x],policy=policy);assert len(r['rejected'])==1
 accept('wrong seed falls back to valid baseline',r,'baseline')
 x=record('wrong-parity',elapsed=80_000_000);x['parity']['native_sha256']=h('bad')
 r=run([b,x],policy=policy);assert len(r['rejected'])==1
 accept('incorrect native reference parity falls back',r,'baseline')
 x=record('stale',elapsed=70_000_000);x['measured_unix']=NOW-Q.TTL-1
 r=run([b,x],policy=policy);assert len(r['rejected'])==1
 accept('stale candidate falls back',r,'baseline')
 x=record('too-big',elapsed=70_000_000,peak=2**64-1)
 accept('extreme u64 measured peak fails budget',run([b,x],mode=2,policy=policy),'baseline')
 x=record('tampered',elapsed=80_000_000)
 def tamper(env,receipts):m,p=receipts['tampered'];receipts['tampered']=(m+b' ',p)
 r=run([b,x],mode=2,policy=policy,mut=tamper);assert len(r['rejected'])==1
 accept('local receipt digest mismatch',r,'baseline')
 for label,mut in [('stale profile',lambda e:e['body'].update(measured_unix=NOW-Q.TTL-1)),('hardware changed',lambda e:e['body']['workload'].update(hardware_profile_sha256=h('changed')))]:
  env,rec=seal_records([b]);mut(env);env=Q.sealed(env['body'])
  try:Q.load_profile(env,WH,w['hardware_profile_sha256'],rec,now=NOW)
  except ValueError:cases.append({'label':label,'refused':True})
  else:raise AssertionError(label)
 def trace(rec,counts,kind='ptrace-user-space-dynamic',region='same-call'):
  rec['instruction_trace']={'kind':kind,'region_sha256':h(region),'fixture_sha256':h('same-trace-fixture'),'elements':100,'counts':counts,'exact_output_check':True}
  return rec
 tb=trace(record('baseline'),[1000,1050,1100])
 tf=trace(record('faster-less-instructions',elapsed=80_000_000),[800,850,900])
 r=run([tb,tf],mode=4,policy=policy)
 assert r['pareto_includes_instruction_count'] and r['audit'][0]['pareto_dominated']
 accept('comparable observed dynamic count objective',r,'faster-less-instructions')
 only=trace(record('count-only'),[400,450,500])
 accept('fewer instructions alone cannot bypass empirical gate',run([tb,only],mode=4,policy=policy),'baseline')
 incompatible=trace(record('count-other-region',elapsed=80_000_000),[100,110,120],region='different-call')
 accept('incomparable trace refuses instruction objective candidate',run([tb,incompatible],mode=4,policy=policy),'baseline')
 fake=trace(record('logical-not-instructions',elapsed=80_000_000),[100,110,120],kind='logical-operations')
 r=run([tb,fake],mode=4,policy=policy);assert len(r['rejected'])==1
 accept('logical operations cannot masquerade as dynamic count',r,'baseline')
 try:run([b,tf],mode=4,policy=policy)
 except ValueError:cases.append({'label':'missing baseline trace refuses instruction objective','refused':True})
 else:raise AssertionError('missing baseline count accepted')
 assert len(cases)==21
 return {'synthetic_controls':len(cases),'all_pass':True,'cases':cases,'policy':'native' if isinstance(policy,Q.Native) else 'independent-reference-only'}
if __name__=='__main__':
 policy=Q.Native(sys.argv[1],sys.argv[2]) if len(sys.argv)==3 else Q.Reference()
 print(json.dumps(main(policy),indent=2))
