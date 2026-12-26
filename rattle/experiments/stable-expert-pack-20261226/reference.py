import json, random, hashlib
MAX_ROWS=1048576
MAX_E=256
MAX_K=8
def shape(routes,e,k):
    if type(e) is not int or not 1<=e<=MAX_E or type(k) is not int or not 1<=k<=min(e,MAX_K): raise ValueError('dimensions')
    if len(routes)%k or not 1<=len(routes)//k<=MAX_ROWS: raise ValueError('rows')
    for s in range(0,len(routes),k):
        row=routes[s:s+k]
        if any(type(x) is not int or not 0<=x<e for x in row) or len(set(row))!=k: raise ValueError('route')
def pack(routes,e,k):
    shape(routes,e,k)
    counts=[0]*e
    for x in routes: counts[x]+=1
    offsets=[0]
    for c in counts: offsets.append(offsets[-1]+c)
    pos=offsets[:-1].copy()
    source=[-1]*len(routes); inverse=[-1]*len(routes)
    for i,x in enumerate(routes):
        j=pos[x]; pos[x]+=1
        source[j]=i; inverse[i]=j
    return offsets,source,inverse
def valid(routes,e,k,plan):
    try:
        shape(routes,e,k)
        off,src,inv=plan; n=len(routes)
        if len(off)!=e+1 or len(src)!=n or len(inv)!=n: return False
        if any(type(x) is not int for x in off+src+inv): return False
        if off[0]!=0 or off[-1]!=n or any(not 0<=a<=b<=n for a,b in zip(off,off[1:])): return False
        if any(not 0<=s<n for s in src) or any(not 0<=i<n for i in inv): return False
        for x in range(e):
            last=-1
            for j in range(off[x],off[x+1]):
                i=src[j]
                if i<=last or routes[i]!=x or inv[i]!=j: return False
                last=i
        return all(src[inv[i]]==i for i in range(n))
    except (ValueError,TypeError,IndexError): return False
def oracle(routes,e):
    src=sorted(range(len(routes)),key=lambda i:(routes[i],i))
    return [sum(x<j for x in routes) for j in range(e+1)],src,[src.index(i) for i in range(len(routes))]
def test():
    rng=random.Random(779001)
    rows=words=rev=bad=0
    for t in range(480):
        e=rng.randint(1,32); k=rng.randint(1,min(8,e)); r=rng.randint(1,48)
        rt=[x for _ in range(r) for x in rng.sample(range(e),k)]
        p=pack(rt,e,k); assert valid(rt,e,k,p) and p==oracle(rt,e)
        n=len(rt); w=rng.randint(1,16)
        bits=[rng.getrandbits(32) for _ in range(r*w)]
        a=[bits[(i//k)*w+c] for i in p[1] for c in range(w)]
        b=[bits[(i//k)*w+c] for x in range(e) for i,v in enumerate(rt) if v==x for c in range(w)]
        assert a==b
        rows+=n; words+=len(a)
        off,src,inv=p
        for j in range(e):
            if off[j+1]-off[j]>=2:
                q=src.copy(); q[off[j]:off[j+1]]=reversed(q[off[j]:off[j+1]])
                v=inv.copy()
                for z,i in enumerate(q): v[i]=z
                assert not valid(rt,e,k,(off,q,v)); rev+=1;break
        for mutant in [(off[:-1],src,inv),(off,src[:-1],inv),(off,src,[n]+inv[1:]),(off,[n]+src[1:],inv),(off,src,[False]+inv[1:])]:
            assert not valid(rt,e,k,mutant);bad+=1
    for args in [([],2,1),([0,0],2,2),([2],2,1),([-1],2,1),([True],2,1),([0],0,1),([0],2,0),([0],2,2),([0],257,1)]:
        try: pack(*args)
        except ValueError: bad+=1
        else: raise AssertionError(args)
    return {'cases':480,'routes_exact':rows,'word_copies_exact':words,'reversed_bucket_rejected':rev,'malformed_rejected':bad,'native_gpu':False,'theorem_checked':False}
if __name__=='__main__': print(json.dumps(test(),sort_keys=True))
