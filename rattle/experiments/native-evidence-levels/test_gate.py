import hashlib,json
from runtime_evidence_gate import runtime_claim,HASH_FIELDS,BOOL_FIELDS
h=lambda s:hashlib.sha256(s.encode()).hexdigest()
row={k:h('synthetic '+k) for k in HASH_FIELDS}|{k:True for k in BOOL_FIELDS}|dict(machine_code_class='dynamic_native',runtime_symbol='synthetic_kernel',claimed_cases=3,observed_cases=3,oracle_compared_cases=3,mismatches=0)
assert runtime_claim(row)['admissible'];assert runtime_claim(dict(row,machine_code_class='physical_device'))['admissible']
negative=[]
for k in HASH_FIELDS+BOOL_FIELDS+('runtime_symbol','claimed_cases','observed_cases','oracle_compared_cases','mismatches'):
    n=dict(row);n.pop(k);negative.append(('missing_'+k,n))
for k in HASH_FIELDS:negative.append(('zero_digest_'+k,dict(row,**{k:'0'*64})))
for k in BOOL_FIELDS:negative.extend([('false_'+k,dict(row,**{k:False})),('truthy_not_bool_'+k,dict(row,**{k:1}))])
negative.extend([('same_digest_roles',dict(row,artifact_sha256=row['external_input_manifest_sha256'])),('constant_folded',dict(row,machine_code_class='constant_witness')),('uninspected',dict(row,machine_code_class='unknown')),('reference_only',dict(row,machine_code_class='reference')),('zero_cases',dict(row,claimed_cases=0,observed_cases=0,oracle_compared_cases=0)),('bool_case_count',dict(row,claimed_cases=True,observed_cases=True,oracle_compared_cases=True)),('short_observed',dict(row,observed_cases=2)),('short_compared',dict(row,oracle_compared_cases=2)),('mismatch',dict(row,mismatches=1)),('bool_mismatches',dict(row,mismatches=False)),('blank_symbol',dict(row,runtime_symbol='  ')),('wrong_digest',dict(row,artifact_sha256='x'*64)),('nonmapping',None)])
for name,n in negative:assert not runtime_claim(n)['admissible'],name
print(json.dumps(dict(positive=2,negative_rejected=len(negative),negative_names=[k for k,_ in negative],scope='synthetic structural gate tests; no execution/attestation validation'),indent=2))
