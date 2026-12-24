#!/usr/bin/env python3
import quality_host as Q,diagnostic_host as D,copy,json,sys
def h(x):return Q.sha(x.encode())
identity={'hardware_profile_sha256':h('synthetic-target'),'affinity_sha256':h('synthetic-affinity'),'cache_condition':'warm-verified','working_set_bytes':134217728,'isa':'synthetic-isa','dtype':'fp32','threads':1,'workload_sha256':h('synthetic-workload')}
ih=Q.sha(Q.canon(identity))
def phase_rows(w,k,m,a,s,separate=True):
 return [{'rep':i,'input_sha256':h('input'),'output_sha256':h('output'),'exact':True,'wall_ns':w,'kernel_ns':k,'movement_ns':m,'alloc_ns':a,'storage_ns':s,'nonoverlap':separate,'movement_isolated':separate,'allocation_isolated':separate,'storage_isolated':separate} for i in range(3)]
def main(policy):
 # These records assert measured-shaped data only as synthetic control; not
 # actual hardware measurements. The tests never rank a real remedy.
 r={'schema':'exclusive-optimizer-phases-v1','identity':identity,'actual_measured':True,'measured_unix':1,'input_sha256':h('input'),'output_sha256':h('output'),'arms':{'preallocated':phase_rows(100,10,70,5,5),'alloc_included':phase_rows(200,10,70,110,5)}}
 out=D.diagnose_record(r,policy,ih,Q.sha(Q.canon(r)),now=1);assert out['arms']['preallocated']['consistent_dominance']==D.LABELS[2] and out['arms']['alloc_included']['consistent_dominance']==D.LABELS[3] and out['repeatable_preallocation_wall_gain_at_least_3pct']
 x=copy.deepcopy(r);x['arms']['preallocated']=phase_rows(100,10,70,5,5,False)
 assert D.diagnose_record(x,policy,ih,Q.sha(Q.canon(x)),now=1)['arms']['preallocated']['consistent_dominance']==D.LABELS[0]
 x=copy.deepcopy(r);x['arms']['preallocated']=phase_rows(100,70,70,5,5)
 assert D.diagnose_record(x,policy,ih,Q.sha(Q.canon(x)),now=1)['arms']['preallocated']['consistent_dominance']==D.LABELS[0]
 x=copy.deepcopy(r);x['arms']['preallocated'][0]['output_sha256']=h('wrong')
 try:D.diagnose_record(x,policy,ih,Q.sha(Q.canon(x)),now=1)
 except ValueError:pass
 else:raise AssertionError('bad parity admitted')
 cal={'schema':'memory-bandwidth-v1','identity':identity,'actual_measured':True,'measured_unix':1,'byte_kind':'logical','input_sha256':h('input'),'output_sha256':h('output'),'rows':[{'rep':i,'exact':True,'input_sha256':h('input'),'output_sha256':h('output'),'traffic_bytes':1000000,'elapsed_ns':100000} for i in range(3)]}
 est=D.roofline_estimate(cal,policy,ih,1000000,'logical',Q.sha(Q.canon(cal)),now=1);assert est['idealized_transfer_ns_floor']==100000
 try:D.roofline_estimate(cal,policy,ih,1000000,'hardware-counter',Q.sha(Q.canon(cal)),now=1)
 except ValueError:pass
 else:raise AssertionError('byte kind conflated')
 try:D.roofline_estimate(cal,policy,ih,2**64-1,'logical',Q.sha(Q.canon(cal)),now=1)
 except ValueError:pass
 else:raise AssertionError('overflow estimate admitted')
 try:D.diagnose_record(r,policy,ih,Q.sha(Q.canon(r)),now=Q.TTL+2)
 except ValueError:pass
 else:raise AssertionError('stale phases admitted')
 return {'synthetic_only':True,'controls':8,'all_pass':True,'phase_result':out,'roofline_estimate':est}
if __name__=='__main__':
 p=Q.Native(sys.argv[1],sys.argv[2]) if len(sys.argv)==3 else Q.Reference()
 print(json.dumps(main(p),indent=2))
