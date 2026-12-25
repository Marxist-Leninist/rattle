from audit import *
T=3;rows=[[2.,0,0,0],[-2.,0,0,0],[0,2.,0,0],[0,-2.,0,0],[0,0,2.,0],[0,0,-2.,0],[0,0,0,2.],[0,0,0,-2.]]
cb=codebook_metrics(rows,1.,usage=[1]*8)
record=dict(schema='dblock-runtime-observations.v1',T=T,mask=[expected(T,q,k) for q in range(2*T) for k in range(2*T)],perturbations=dict(future_clean_maxabs=0.,past_other_noisy_maxabs=0.,future_other_noisy_maxabs=0.,target_changed_same_prefix_rng_maxabs=0.,own_noisy_positive_maxabs=1.),codebook=dict(rows=rows,sigma_data=1.,prior_sha=cb['sha256'],usage=[1]*8,optimizer_member=False,requires_grad=False),schedule=dict(lo=.05,hi=5.,inference_sigmas=karras(.05,5.,16),draws=800,law='loguniform',hist=[100]*8),source_supported=True,finite_loss=True,finite_grad=True,finite_params=True,dev_bpb=3.,best_dev_bpb=3.,rollback_verified=True)
p=dict(perturbation_tolerance=1e-6,min_bin_observed=20,max_dev_drift=.2)
assert runtime_review(record,p)['decision']['action']=='CONTINUE'
record['perturbations']['past_other_noisy_maxabs']=.1;assert runtime_review(record,p)['decision']['action']=='STOP_ROLLBACK'
record['perturbations']['past_other_noisy_maxabs']=0.;record['perturbations']['own_noisy_positive_maxabs']=0.;assert runtime_review(record,p)['decision']['action']=='STOP_ROLLBACK'
record['perturbations']['own_noisy_positive_maxabs']=1.;record['mask'][T*2*T+T+1]=True;assert runtime_review(record,p)['decision']['action']=='STOP_ROLLBACK'
record['mask']=[expected(T,q,k) for q in range(2*T) for k in range(2*T)];record['schedule']['hist']=[800,0,0,0,0,0,0,0]
assert runtime_review(record,p)['decision']['action']=='STOP_ROLLBACK'
print('RUNTIME_REVIEW_FIXTURE_PASS positive and prior-noisy, no-op control, wrong mask, unobserved sigma bin rejected; no trainer mutation')
