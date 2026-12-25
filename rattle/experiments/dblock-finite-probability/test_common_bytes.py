from common_byte_compare import *
from ctmc_oracle import distribution,conditional_complete
tokens=(b'a',b'b',b'ab')
def ar(h):
 if len(h)==3:return [0,0,0,1]
 if not h:return [F(1,4),F(1,4),F(1,4),F(1,4)]
 return [F(1,5),F(1,5),F(1,5),F(2,5)]
d=finite_token_distribution(tokens,ar,3)
for w,p in d.items():assert target_byte_mass(w,tokens,ar,3)==p
# b'ab' contains token path [ab] plus [a,b], both followed by EOS.
assert d[b'ab']==F(1,4)*F(2,5)+F(1,4)*F(1,5)*F(2,5)
canonical=F(1,4)*F(2,5);assert d[b'ab']>canonical
ar2=condition_length(d,2);assert sum(ar2.values())==1
def ct_cond(state,i):return [F(1,2),F(1,2)]
ct=distribution(2,2,[1,1],1,ct_cond)
ctx=conditional_complete(ct,(0,1))['sequence_given_complete'];assert ctx[0]<=F(1,4)<=ctx[1]
def model(name,tokenizer,p,event):
 return dict(model_sha=name*64,dataset_sha='d'*64,split_sha='e'*64,event_condition=event,normalized_byte_certificate_sha=name*64,tokenizer_sha=tokenizer*64,records=[dict(document_sha=event_sha(b'ab'),bytes=2,p_lower=p[0],p_upper=p[1])],selection_split='none',evaluation_split='test')
a=model('a','c',(ar2[b'ab'],ar2[b'ab']),'complete_byte_length_2')
b=model('b','f',ctx,'complete_byte_length_2')
z=compare_models(a,b)
assert z in ('A_CERTIFIED_BETTER','B_CERTIFIED_BETTER','ABSTAIN_BOUND_OVERLAP')
b['event_condition']='unconditional_eos';assert compare_models(a,b)=='ABSTAIN_OBSERVABLE'
b['event_condition']='complete_byte_length_2';b['records'][0]['bytes']=3;assert compare_models(a,b)=='ABSTAIN_DOCUMENT_OR_DENOMINATOR'
bad=0
def invalid(fn):
 global bad
 try:fn()
 except ValueError:bad+=1;return
 raise AssertionError('accepted')
invalid(lambda:finite_token_distribution(tokens,lambda _: [F(1,4)]*4,1))
invalid(lambda:aggregate(a['records']*2))
print('COMMON_BYTES_PASS exact ar byte distribution',len(d),'texts, all target DP equal; ambiguous b\'ab\' canonical',str(canonical),'sum-all-paths',str(d[b'ab']),'conditioned length2',str(ar2[b'ab']),'CT conditional 1/4; comparison',z,'and two observable/denominator abstentions,',bad,'malformed controls')
