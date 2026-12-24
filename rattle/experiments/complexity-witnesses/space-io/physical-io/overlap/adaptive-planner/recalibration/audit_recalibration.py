#!/usr/bin/env python3
"""Independent semantic audit of fresh calibration, no new benchmark launches."""
import pathlib as P,json,hashlib,statistics as S,sys
stage=P.Path(sys.argv[1]).resolve();w=stage/'fresh-work'
def h(p):
 d=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024**2),b''):d.update(b)
 return d.hexdigest()
# Independent direct byte formula, not the calibration script's LUT/struct method.
raw=(w/'baseline'/'input.bin').read_bytes();n=len(raw);assert n==4*1024**2
expected=bytearray(4*n)
expected[0::4]=b'\x80'*n;expected[2::4]=b'\x80'*n
expected[1::4]=bytes(0x3f if b&8 else 0xbf for b in raw)
expected[3::4]=bytes(0x3f if b&128 else 0xbf for b in raw)
ih=hashlib.sha256(raw).hexdigest();oh=hashlib.sha256(expected).hexdigest()
data={k:json.loads((w/k/'RESULT.json').read_text()) for k in ('baseline','sweep','pipeline')}
assert [(len(data[k]['rows'])) for k in data]==[9,12,6]
for k,x in data.items():
 assert x['input_sha256']==ih and x['output_sha256']==oh
 assert all(v['exact'] is True and v['input_bytes']==n and v['output_bytes']==4*n and v['cancelled_write_bytes']==0 for v in x['rows'])
 assert all(v['read_bytes']>=n and v['write_bytes']>=4*n for v in x['rows'])
# Original loops each hash-verified all 27 outputs. Independently verify one
# representative chosen-result and one hybrid output again (remaining verified raw receipts).
assert h(w/'sweep'/'0-1024.out')==oh
assert h(w/'pipeline'/'0-2.out')==oh
p=json.loads((stage/'fresh.profile.json').read_text());b=p['body']
assert p['sha256']==hashlib.sha256(json.dumps(b,sort_keys=True,separators=(',',':')).encode()).hexdigest()
assert b['origin']=='locally-observed-calibration'
assert b['source']=={'sweep_sha256':h(w/'sweep'/'RESULT.json'),'pipeline_sha256':h(w/'pipeline'/'RESULT.json')}
c=[]
for k in (64,256,1024,4096):
 a=[x for x in data['sweep']['rows'] if x['chunk_kib']==k];assert len(a)==3
 c.append({'id':f'sync-{k}KiB','workers':1,'block_bytes':k*1024,'payload_bytes':k*1024*5,'peak_bytes':max(x['vmhwm_kib'] for x in a)*1024,'median_ns':int(S.median(x['elapsed_ns'] for x in a))})
one=[next(x for x in data['pipeline']['rows'] if x['workers']==1 and x['rep']==i) for i in range(3)]
two=[next(x for x in data['pipeline']['rows'] if x['workers']==2 and x['rep']==i) for i in range(3)]
diff=[v['elapsed_ns']-u['elapsed_ns'] for u,v in zip(one,two)]
wins=sum(x<0 for x in diff)
admitted=wins>=2 and -100*S.median(diff)>=3*S.median(x['elapsed_ns'] for x in one)
if admitted:c.append({'id':'hybrid-2x128KiB','workers':2,'block_bytes':131072,'payload_bytes':1310720,'peak_bytes':max(x['vmhwm_kib'] for x in two)*1024,'median_ns':int(S.median(x['elapsed_ns'] for x in two))})
assert b['candidates']==c and b['hybrid_policy']=={'paired_wins':wins,'paired_delta_ns':diff,'admitted':admitted}
actual=json.loads((stage/'calibration.log').read_text().splitlines()[-1])
reused=json.loads((stage/'reuse.log').read_text())
assert actual==reused and actual['budget_bytes']==12*1024**2 and actual['reserve_bytes']==3*1024**2
eligible=[max(x['payload_bytes'],x['peak_bytes'])<=actual['budget_bytes']-actual['reserve_bytes'] for x in c]
opts=[(x['median_ns'],x['payload_bytes'],i,x) for i,x in enumerate(c) if eligible[i]]
assert actual['candidate_eligible']==eligible and actual['chosen']==min(opts)[3]
assert json.loads((stage/'refused.log').read_text())=={'status':'refused','reason':'stale profile: calibration required'}
assert not (stage/'should-not-create').exists() and not (stage/'should-not-create.profile.json').exists()
# Store no machine identity or path; only bind the private profile by digest.
receipt={'input_sha256':ih,'output_sha256':oh,'exact_runs':27,'representative_outputs_rehashed':2,
 'profile_origin':b['origin'],'profile_sha256':p['sha256'],'profile_file_sha256':h(stage/'fresh.profile.json'),
 'result_sha256':{k:h(w/k/'RESULT.json') for k in data},'candidate_oracle':c,'actual_selection':actual,'hybrid_policy':b['hybrid_policy'],
 'stale_without_authorization_refused':True,'opt_in_calibration_succeeded':True,'fresh_profile_reuse_no_duplicate_calibration':True,
 'stale_refusal_log_sha256':h(stage/'refused.log'),'calibration_log_sha256':h(stage/'calibration.log'),'reuse_log_sha256':h(stage/'reuse.log'),'scope':'Measured same-host synthetic target calibration and exact native policy comparison; profile identity private; no production change or global optimality claim.'}
with (stage/'AUDIT.json').open('x') as f:json.dump(receipt,f,indent=2);f.write('\n')
print(json.dumps(receipt),flush=True)
