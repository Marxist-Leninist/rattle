"""Exact finite translation-validation model; pinned source identity required."""
import itertools, hashlib, json, pathlib, collections
ROOT=pathlib.Path(__file__).parent
src=ROOT/'plan.rt'
assert hashlib.sha256(src.read_bytes()).hexdigest()=='0495746e02fc98c1672c434ef8af3077e74308f183fbba72c27ad29f5493503d'

def source_plan(kinds,mutant=None):
    def next_word(state):
        if state[0] >= 6:
            return next_stack(state)
        index=state[0]; state[0]+=1; return 'G',index
    def next_stack(state):
        offset=state[2]; state[2]+=8
        return 'S',offset+(8 if mutant=='stack_plus_8' else 0)
    def next_float(state):
        index=state[1]
        if index >= (6 if mutant=='float_cap_6' else 8):
            return next_word(state)
        state[1]+=1; return 'F',index
    ours=[0,0,0]; theirs=[0,0,0]; pieces=[]
    for x in kinds:
        # Exactly one eight-byte value, no hidden result or pointer argument.
        on_stack=theirs[1]>=8 if x else theirs[0]>=6
        if mutant=='ours_float_direct_stack' and x and ours[1]>=8:
            a=next_stack(ours)
        else:
            a=next_float(ours) if x else next_word(ours)
        if on_stack and not (mutant=='c_float_spills_to_gpr' and x):
            b=next_stack(theirs)
        else:
            b=next_float(theirs) if x else next_word(theirs)
        pieces.append((a,b))
    return pieces,(ours[2],theirs[2])

def rank_oracle(kinds):
    # Independent prefix ranks instead of counters/allocator functions.
    fp=[i for i,v in enumerate(kinds) if v]
    ip=[i for i,v in enumerate(kinds) if not v]
    fregs=fp[:8]
    c_g=ip[:6]
    r_words=sorted(ip+fp[8:]); r_g=r_words[:6]
    def mapping(g):
        st=[i for i in range(len(kinds)) if i not in g and i not in fregs]
        return ({i:('G',q) for q,i in enumerate(g)}|{i:('F',q) for q,i in enumerate(fregs)}|{i:('S',8*q) for q,i in enumerate(st)},8*len(st))
    r,rs=mapping(r_g); c,cs=mapping(c_g)
    return [(r[i],c[i]) for i in range(len(kinds))],(rs,cs)

def main():
    mutants=['float_cap_6','ours_float_direct_stack','c_float_spills_to_gpr','stack_plus_8']; counts=collections.Counter(); first={}
    patterns=pieces=0
    for n in range(17):
        for kinds in itertools.product((0,1),repeat=n):
            want=rank_oracle(kinds); got=source_plan(kinds)
            assert want==got,(kinds,want,got)
            patterns+=1;pieces+=n
            for q in (0,1):
                slots=[p[q] for p in got[0]]
                assert len(set(slots))==n
                stack=[s[1] for s in slots if s[0]=='S']
                assert stack==list(range(0,got[1][q],8))
                assert all((idx<6 if k=='G' else idx<8) for k,idx in slots if k!='S')
            for m in mutants:
                bad=source_plan(kinds,m)
                if bad!=want:
                    counts[m]+=1
                    first.setdefault(m,dict(kinds=''.join('F' if v else 'I' for v in kinds),expected=want,mutated=bad))
    assert all(counts[m]>0 for m in mutants)
    print(json.dumps(dict(patterns=patterns,argument_pairs=pieces,mutated_pattern_mismatches=counts,first_counterexamples=first,source_sha256=hashlib.sha256(src.read_bytes()).hexdigest()),indent=2))
if __name__=='__main__': main()
