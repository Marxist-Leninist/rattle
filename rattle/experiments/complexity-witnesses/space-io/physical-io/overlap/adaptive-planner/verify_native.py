#!/usr/bin/env python3
import itertools,json,pathlib as P,random,sys,time
import host_profile as H
root=P.Path(__file__).resolve().parent
target=P.Path(sys.argv[1]);lib=P.Path(sys.argv[2]);sweep=P.Path(sys.argv[3]);pipeline=P.Path(sys.argv[4]);profile=P.Path(sys.argv[5])
n=H.Native(root/'planner.so',H.filehash(root/'planner.so'))
# Independent exact finite ranking controls. All 16 eligibility masks, all
# 3^4 time assignments, all 2^4 equal/non-equal payload assignments.
count=0
for flags in itertools.product((0,1),repeat=4):
 for ts in itertools.product((1,2,3),repeat=4):
  for ps in itertools.product((1,2),repeat=4):
   args=[v for row in zip(flags,ts,ps) for v in row]
   opts=[(ts[i],ps[i],i) for i in range(4) if flags[i]]
   want=min(opts)[2]+1 if opts else 0
   assert n.pick4(*args)==want;count+=1
assert count==20736
rng=random.Random(3391);ec=0;maxu=2**64-1
for _ in range(4096):
 vals=[rng.choice([0,1,maxu,maxu-1,rng.randrange(maxu+1)]) for i in range(5)]
 payload,peak,ns,budget,reserve=vals;ok=rng.randrange(2)
 exp=int(ok and payload>0 and peak>0 and ns>0 and reserve<=budget and max(payload,peak)<=budget-reserve)
 assert n.eligible(ok,payload,peak,ns,budget,reserve)==exp;ec+=1
assert n.eligible(2,1,1,1,maxu,0)==0
for b,s in [(0,4),(1,1),(65536,4),(2**32-1,8),(2**32,4),(maxu,8),(4096,0),(4096,9)]:
 expected=b*(1+s) if 0<b<=2**32-1 and 1<=s<=8 else 0
 assert n.payload(b,s)==expected
for inp,b,a in [(4194304,65536,4096),(4194303,65536,4096),(4194304,0,4096),(4194304,65536,0),(1,4096,4096),(maxu,1,1)]:
 expected=int(0<b<=inp and a>0 and inp%b==0 and b%a==0)
 assert n.layout(inp,b,a)==expected
body=H.load_checked(profile,target,lib,sweep,pipeline)
# Bound actual target choices using measured max peak + fixed reserve.
choices=[]
for mb in (4,6,7,12,30):
 r=H.select(body,n,mb*H.MIB,3*H.MIB)
 choices.append(r)
assert choices[0]['chosen'] is None
assert choices[1]['chosen']['id']=='sync-64KiB'
assert choices[2]['chosen']['id']=='sync-256KiB'
# 256 is faster than 1MiB in this measured run, so still selected at 12MiB.
assert choices[3]['chosen']['id']=='sync-256KiB'
assert choices[4]['chosen']['id']=='sync-4096KiB'
assert H.select(body,n,30*H.MIB,3*H.MIB,available_override=4*H.MIB)['chosen'] is None
# Classify actual sequential phase samples rather than summing medians.
phases=[]
for x in json.loads(sweep.read_text())['rows']:
 st=x['read_ns']+x['write_ns']+x['sync_ns'];k=x['compute_ns'];w=x['elapsed_ns']
 assert k+st<=w
 got=n.classify(1,w,k,0,st)
 oracle=3 if 2*st>=w else 1 if 2*k>=w else 4
 assert got==oracle;phases.append({'chunk_kib':x['chunk_kib'],'rep':x['rep'],'class':got})
for x in json.loads(pipeline.read_text())['rows']:
 assert n.classify(0,x['elapsed_ns'],x['compute_sum_ns'],0,x['read_sum_ns']+x['write_sum_ns']+x['sync_ns'])==0
assert n.classify(1,maxu,maxu,1,0)==0
assert n.classify(1,10,4,6,0)==2 and n.classify(1,10,5,0,5)==3
refusals=[]
for name,mut in [
 ('changed-digest',lambda e:e['body']['identity'].update(direct_alignment=8192)),
 ('resealed-changed-identity',lambda e:e.update(H.seal(dict(e['body'],identity=dict(e['body']['identity'],direct_alignment=8192))))),
 ('resealed-stale',lambda e:e.update(H.seal(dict(e['body'],calibrated_unix=int(time.time())-3601)))),
 ('resealed-altered-candidate',lambda e:e.update(H.seal(dict(e['body'],candidates=[dict(e['body']['candidates'][0],median_ns=1)]+e['body']['candidates'][1:]))))]:
 e=json.loads(profile.read_text());mut(e);p=root/(name+'.private.json');H.save_new(p,e)
 try:H.load_checked(p,target,lib,sweep,pipeline)
 except ValueError:refusals.append(name)
 else:raise RuntimeError('invalid profile admitted: '+name)
result={'planner_dso_sha256':H.filehash(root/'planner.so'),'argmin_cases':count,'eligibility_cases':ec,'layout_cases':6,'payload_cases':8,
 'actual_choices':choices,'phase_classes':phases,'overlap_rejected_cases':6,'profile_refusals':refusals,'hybrid_policy':body['hybrid_policy'],
 'origin':body['origin'],'result_hashes':body['source'],'all_pass':True,'scope':'Native exported scalar wrappers and host validation empirical; helper contracts separately theorem/MIR checked. DSO link unproved; no production changes.'}
H.save_new(root/'NATIVE-RECEIPT.json',result)
print(json.dumps(result),flush=True)
