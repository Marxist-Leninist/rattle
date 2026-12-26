"""Fail closed on structurally incomplete native-runtime claims; does not verify bytes or attestations."""
import re
HASH=re.compile(r'^[0-9a-f]{64}$')
HASH_FIELDS=('artifact_sha256','external_input_manifest_sha256','observed_output_manifest_sha256','independent_oracle_source_sha256','dynamic_dispatch_trace_sha256','observations_receipt_sha256')
BOOL_FIELDS=('artifact_bytes_verified','external_inputs_observed','observable_outputs_captured','independent_oracle_reviewed','dynamic_dispatch_observed')

def runtime_claim(row):
    """Return explicit admissibility reasons; this gate cannot infer truth of any supplied fact."""
    if not isinstance(row,dict):return {'admissible':False,'reasons':['record_not_mapping']}
    reasons=[]
    hashes=[]
    for field in HASH_FIELDS:
        v=row.get(field)
        if not isinstance(v,str) or HASH.fullmatch(v) is None or v=='0'*64: reasons.append('missing_or_invalid_'+field)
        else: hashes.append(v)
    if len(hashes)!=len(set(hashes)):reasons.append('evidence_roles_reuse_digest')
    for field in BOOL_FIELDS:
        if row.get(field) is not True:reasons.append('unverified_'+field)
    if row.get('machine_code_class') not in ('dynamic_native','physical_device'):reasons.append('not_observed_dynamic_machine_code')
    symbol=row.get('runtime_symbol')
    if not isinstance(symbol,str) or not symbol.strip():reasons.append('missing_runtime_symbol')
    n=row.get('claimed_cases');observed=row.get('observed_cases');compared=row.get('oracle_compared_cases')
    if type(n) is not int or n<1:reasons.append('invalid_claimed_cases')
    if type(observed) is not int or type(compared) is not int or type(n) is not int or observed!=n or compared!=n:reasons.append('unmatched_runtime_coverage')
    if row.get('mismatches') != 0 or type(row.get('mismatches')) is not int:reasons.append('nonzero_or_unknown_mismatches')
    return {'admissible':not reasons,'reasons':reasons,'scope':'structural metadata only; no truth, proof, semantic independence, or authorization claim'}
