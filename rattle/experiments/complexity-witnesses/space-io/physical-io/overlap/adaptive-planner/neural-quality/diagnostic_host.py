#!/usr/bin/env python3
"""Measured phase diagnosis; no automatic deployment or invented bandwidth."""
import statistics as S,time
import quality_host as Q
LABELS={0:'unknown/refused',1:'kernel',2:'separately measured memory movement/output write',3:'allocation/first-touch',4:'storage',5:'mixed'}
def validated_identity(identity,expected):
 require=Q.require
 require(set(identity)=={'hardware_profile_sha256','affinity_sha256','cache_condition','working_set_bytes','isa','dtype','threads','workload_sha256'},'phase identity incomplete')
 for k in ('hardware_profile_sha256','affinity_sha256','workload_sha256'):Q.digest(identity[k])
 Q.positive(identity['working_set_bytes']);Q.positive(identity['threads'])
 require(identity['cache_condition'] in ('cold-verified','warm-verified','unknown'),'invalid cache condition')
 require(type(identity['isa']) is str and len(identity['isa'])>0 and type(identity['dtype']) is str and len(identity['dtype'])>0,'ISA/dtype missing')
 require(Q.sha(Q.canon(identity))==Q.digest(expected),'phase hardware/cache/working set changed')
def checked(policy,n,args):
 x=getattr(policy,n)(*args);y=getattr(Q.Reference,n)(*args)
 Q.require(x==y,'native phase/roofline check differs from independent oracle');return x
def validate_receipt(receipt,expected_receipt_sha,now):
 Q.require(Q.sha(Q.canon(receipt))==Q.digest(expected_receipt_sha),"phase receipt digest mismatch")
 now=int(time.time()) if now is None else Q.u64(now)
 Q.require(0<=now-Q.u64(receipt["measured_unix"])<=Q.TTL,"stale/future phase or bandwidth receipt")
def diagnose_record(receipt,policy,expected_identity_sha,expected_receipt_sha,now=None):
 validate_receipt(receipt,expected_receipt_sha,now)
 Q.require(receipt['schema']=='exclusive-optimizer-phases-v1','unknown phase schema')
 identity=receipt['identity'];validated_identity(identity,expected_identity_sha)
 Q.require(receipt['measured_unix']>0 and receipt['actual_measured'] is True,'not measured')
 input_hash=Q.digest(receipt['input_sha256']);output_hash=Q.digest(receipt['output_sha256'])
 arms=receipt['arms'];Q.require(set(arms)=={'preallocated','alloc_included'},'matched timing arms required')
 report={};classified=[]
 for name,rows in arms.items():
  Q.require(len(rows)==3 and {x['rep'] for x in rows}=={0,1,2},'three paired repeats required')
  out=[]
  for x in sorted(rows,key=lambda r:r['rep']):
   Q.require(x['input_sha256']==input_hash and x['output_sha256']==output_hash and x['exact'] is True,'matched parity failed')
   wall=Q.positive(x['wall_ns']);kernel=Q.u64(x['kernel_ns']);movement=Q.u64(x['movement_ns']);alloc=Q.u64(x['alloc_ns']);storage=Q.u64(x['storage_ns'])
   separate=int(x['nonoverlap'] is True and x['movement_isolated'] is True and x['allocation_isolated'] is True and x['storage_isolated'] is True)
   # Unknown intervals are never inserted as zero to infer causation. Kernel
   # phase may still include instructions and cache traffic not independently separated.
   cls=checked(policy,'diagnose',(separate,wall,kernel,movement,alloc,storage))
   out.append({'rep':x['rep'],'class':LABELS[cls],'wall_ns':wall,'kernel_ns':kernel,'movement_ns':movement,'alloc_ns':alloc,'storage_ns':storage})
  labels=[x['class'] for x in out]
  report[name]={'rows':out,'consistent_dominance':labels[0] if len(set(labels))==1 else 'variable/mixed'}
 a=report['alloc_included']['rows'];p=report['preallocated']['rows']
 pairs=zip(a,p)
 args=[v for x,y in pairs for v in (x['wall_ns'],y['wall_ns'],max(1,(x['wall_ns']*3+99)//100))]
 alloc_adv=bool(checked(policy,'wins_three',args))
 # This is observed allocation-arm effect, not a strict causal decomposition
 # unless exclusive interval measurements support it.
 return {'arms':report,'repeatable_preallocation_wall_gain_at_least_3pct':alloc_adv,
  'scope':'Exclusive measured phase classification only; unseparated cache/DRAM effects not inferred from subtraction.'}
def roofline_estimate(calibration,policy,expected_identity_sha,traffic_bytes,traffic_kind,expected_receipt_sha,now=None):
 validate_receipt(calibration,expected_receipt_sha,now)
 validated_identity(calibration['identity'],expected_identity_sha)
 Q.require(calibration['schema']=='memory-bandwidth-v1' and calibration['actual_measured'] is True,'unmeasured bandwidth')
 Q.require(calibration['identity']['cache_condition']!='unknown','unqualified cache condition for bandwidth estimate')
 Q.digest(calibration['input_sha256']);Q.digest(calibration['output_sha256'])
 Q.require(traffic_kind in ('logical','hardware-counter') and calibration['byte_kind']==traffic_kind,'byte accounting kinds cannot be mixed')
 Q.require(0<Q.u64(traffic_bytes)<=2**32-1,'bytes outside bounded estimate')
 rows=calibration['rows'];Q.require(len(rows)==3 and {x['rep'] for x in rows}=={0,1,2},'three measured copy repeats required')
 bw=[]
 for r in rows:
  Q.require(r['exact'] is True and r['output_sha256']==calibration['output_sha256'] and r['input_sha256']==calibration['input_sha256'],'copy parity failed')
  b=Q.positive(r['traffic_bytes']);ns=Q.positive(r['elapsed_ns'])
  result=b*1_000_000_000//ns;Q.positive(result);bw.append(result)
 bandwidth=int(S.median(bw));estimate=checked(policy,'roofline_floor_ns',(traffic_bytes,bandwidth))
 return {'calibrated_bandwidth_bytes_per_second':bandwidth,'idealized_transfer_ns_floor':estimate,'byte_kind':traffic_kind,
  'scope':'Arithmetic estimate from measured copy rate under matched identity; not a physical lower bound or guarantee of sustained bandwidth.'}
def remedy_candidates(label):
 # Proposals only. The measured quality/parity/performance/memory gate must
 # separately admit each actual implementation before it can be selected.
 return {
  LABELS[1]:['fused arithmetic/update','measured ISA-specific SIMD'],
  LABELS[2]:['fuse update and output write','reuse buffer','tile/coalesce','bounded overlap'],
  LABELS[3]:['preallocate/reuse buffers','separate first-touch measurement'],
  LABELS[4]:['coalesce storage requests','bounded overlap'],
 }.get(label,[])
