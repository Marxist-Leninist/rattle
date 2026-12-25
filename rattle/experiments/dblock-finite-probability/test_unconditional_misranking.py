from common_byte_compare import finite_token_distribution,target_byte_mass,compare_models,event_sha
from fractions import Fraction as F
from itertools import product
import hashlib,json,copy

A_tokens=(b'a',b'b',b'ab')
def A(h):
    if len(h)==3:return [0,0,0,1]
    if not h:return [F(1,4)]*4
    return [F(1,5),F(1,5),F(1,5),F(2,5)]
B_tokens=(b'ab',b'x')
def B(h):
    if h:return [0,0,1]
    return [F(11,100),F(89,100),0]

def independent(tokens,f,horizon):
    # Enumerate every fixed-length token history then terminating EOS, independently
    # of the production comparator's recursion and target-prefix DP.
    out={};paths={};eos=len(tokens)
    for length in range(horizon+1):
        for h in product(range(eos),repeat=length):
            p=F(1)
            for t in range(length):p*=F(f(h[:t])[h[t]])
            p*=F(f(h)[eos])
            if p:
                paths[h]=p
                w=b''.join(tokens[t] for t in h)
                out[w]=out.get(w,F(0))+p
    assert sum(paths.values())==sum(out.values())==1
    return out,paths
def identity(dist):
    return hashlib.sha256(json.dumps([[w.hex(),p.numerator,p.denominator] for w,p in sorted(dist.items())],separators=(',',':')).encode()).hexdigest()
def row(name,tok,dist,lo,hi,event='unconditional_eos'):
    return dict(model_sha=event_sha(name.encode()),dataset_sha='d'*64,split_sha='e'*64,event_condition=event,
        normalized_byte_certificate_sha=identity(dist),tokenizer_sha=event_sha(b'|'.join(tok)),
        records=[dict(document_sha=event_sha(b'ab'),bytes=2,p_lower=lo,p_upper=hi)],
        selection_split='none',evaluation_split='test')

ad,ap=independent(A_tokens,A,3);bd,bp=independent(B_tokens,B,1)
assert finite_token_distribution(A_tokens,A,3)==ad
b_raw=finite_token_distribution(B_tokens,B,1)
assert sum(b_raw.values())==1 and all(p>=0 for p in b_raw.values())
assert {w:p for w,p in b_raw.items() if p}==bd
assert b_raw[b'']==0 and target_byte_mass(b'',B_tokens,B,1)==0
assert all(target_byte_mass(w,A_tokens,A,3)==p for w,p in ad.items())
assert all(target_byte_mass(w,B_tokens,B,1)==p for w,p in bd.items())
canonical=ap[(2,)];alternate=ap[(0,1)]
assert canonical==F(1,10) and alternate==F(1,50)
assert [h for h in ap if b''.join(A_tokens[t] for t in h)==b'ab']==[(2,),(0,1)]
assert ad[b'ab']==canonical+alternate==F(3,25)
assert bd[b'ab']==bp[(0,)]==F(11,100)
# Before expanding alternate prefix [a,b], all unresolved event mass is
# bounded by the prefix's probability irrespective of subsequent EOS.
prefix=F(A(())[0])*F(A((0,))[1]);assert prefix==F(1,20)
lo,hi=canonical,canonical+prefix
assert lo==F(1,10) and hi==F(3,20) and lo<=ad[b'ab']<=hi
assert canonical<bd[b'ab']<ad[b'ab']
ar=row('A',A_tokens,ad,ad[b'ab'],ad[b'ab'])
br=row('B',B_tokens,bd,bd[b'ab'],bd[b'ab'])
partial=row('A',A_tokens,ad,lo,hi)
# Canonical-only point is knowingly invalid evidence for A's byte event:
# the comparator trusts externally supplied mass bounds. This negative
# demonstration shows why exact certificate validation matters.
canonical_wrong=row('A',A_tokens,ad,canonical,canonical)
assert compare_models(canonical_wrong,br)=='B_CERTIFIED_BETTER'
assert compare_models(partial,br)=='ABSTAIN_BOUND_OVERLAP'
assert compare_models(ar,br)=='A_CERTIFIED_BETTER'
assert compare_models(br,ar)=='B_CERTIFIED_BETTER'
# Event mismatch and denominator mismatch still abstain.
wrong=copy.deepcopy(br);wrong['event_condition']='complete_byte_length_2'
assert compare_models(ar,wrong)=='ABSTAIN_OBSERVABLE'
wrong=copy.deepcopy(br);wrong['records'][0]['bytes']=3
assert compare_models(ar,wrong)=='ABSTAIN_DOCUMENT_OR_DENOMINATOR'
bad=0
def reject(f):
    global bad
    try:f()
    except ValueError:bad+=1;return
    raise AssertionError('accepted malformed')
reject(lambda:finite_token_distribution(B_tokens,lambda h:[F(11,100),F(89,100),F(1,100)],1))
reject(lambda:finite_token_distribution(B_tokens,lambda h:[F(11,100),F(89,100),0],1))
reject(lambda:compare_models(row('A',A_tokens,ad,F(3,20),F(1,10)),br))
reject(lambda:compare_models(row('A',A_tokens,ad,F(0),F(0)),br))
wrong=copy.deepcopy(ar);wrong['selection_split']='test'
reject(lambda:compare_models(wrong,br))
wrong=copy.deepcopy(ar);wrong['records']*=2
reject(lambda:compare_models(wrong,br))
print('UNCONDITIONAL_MISRANKING_PASS A canonical 1/10 + alternate 1/50 = 3/25; B 11/100; normalized distributions',len(ad),len(bd),'texts; canonical WRONG B_CERTIFIED_BETTER; interval [1/10,3/20] ABSTAIN_BOUND_OVERLAP; all-path A_CERTIFIED_BETTER; reverse B_CERTIFIED_BETTER; 2 mismatch abstentions;',bad,'malformed rejects')
