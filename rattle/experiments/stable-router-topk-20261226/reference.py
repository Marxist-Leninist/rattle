import math, random, struct, json
def f32(x): return struct.unpack('<f',struct.pack('<f',x))[0]
def bits(x): return struct.pack('<f',x).hex()
def eligible(s,m,k):
    if not 1<=len(s)<=256 or len(s)!=len(m) or type(k)!=int or not 1<=k<=8: raise ValueError('shape')
    if any(type(v)!=int or v not in (0,1) for v in m): raise ValueError('mask')
    if any(v and not math.isfinite(x) for x,v in zip(s,m)): raise ValueError('finite')
    if sum(m)<k: raise ValueError('not enough experts')
def oracle(s,m,k):
    eligible(s,m,k)
    return sorted((i for i,v in enumerate(m) if v),key=lambda i:(-s[i],i))[:k]
def candidate(s,m,k, reverse=False, omit=False):
    eligible(s,m,k); best=[]
    for i,v in enumerate(m):
        if not v or (omit and i==0): continue
        p=0
        while p<len(best) and (s[best[p]]>s[i] or (s[best[p]]==s[i] and (best[p]>i if reverse else best[p]<i))): p+=1
        if p<k: best.insert(p,i); best=best[:k]
    return best
def check():
    rng=random.Random(496751); cases=ties=values=reverse=omit=0
    for _ in range(1200):
        e=rng.randint(1,256); k=rng.randint(1,min(8,e))
        s=[f32(rng.choice([-0.0,0.0,1.0,-1.0,2.0,-2.0,rng.uniform(-30,30)])) for _ in range(e)]
        m=[int(rng.random()>.22) for _ in range(e)]
        for i in rng.sample(range(e),k): m[i]=1
        a=oracle(s,m,k); b=candidate(s,m,k)
        assert a==b and len(set(b))==k and all(m[i] for i in b)
        assert [bits(s[i]) for i in a]==[bits(s[i]) for i in b]
        cases+=1; values+=k; ties+=int(any(s[x]==s[y] for x,y in zip(a,a[1:])))
        reverse+=int(candidate(s,m,k,reverse=True)!=a); omit+=int(candidate(s,m,k,omit=True)!=a)
    bad=[([],[],1),([1.],[1],0),([1.],[1],9),([1.],[0],1),([1.],[2],1),([math.nan],[1],1),([math.inf],[1],1),([1.],[],1),([1.]*257,[1]*257,1)]
    rejected=0
    for x in bad:
        try: candidate(*x)
        except ValueError: rejected+=1
        else: raise AssertionError(x)
    assert candidate([math.nan, -0.0,0.0],[0,1,1],2)==[1,2]
    return dict(cases=cases,exact_selected_indices=values,tied_cases=ties,reversed_tie_mutant_changed=reverse,omitted_expert_mutant_changed=omit,invalid_rejected=rejected,masked_nan_ignored=True,actual_cuda_run=False,actual_rattle_verdict=False)
if __name__=='__main__': print(json.dumps(check(),sort_keys=True))
