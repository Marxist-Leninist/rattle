import ctypes as C
import struct, random, math
from pathlib import Path
lib=C.CDLL(str(Path(__file__).resolve().parent/'libcount13.so'))
lib.ct_blocks.argtypes=[C.c_void_p,C.c_size_t]*3
lib.ct_blocks.restype=C.c_uint64
lib.ct_rank.argtypes=[C.c_void_p,C.c_size_t]*7
lib.ct_rank.restype=C.c_uint64
def arr(t, vals):
    return (t*len(vals))(*vals)
def block(order,ctx):
    row=bytearray(64)
    struct.pack_into('<I',row,24,order)
    for j,v in enumerate(ctx): struct.pack_into('<I',row,28+4*j,v)
    return row
def query_blocks(entries,q):
    data=b''.join(block(d,k) for d,k in entries)
    a=arr(C.c_uint8,data); b=arr(C.c_uint32,q); out=(C.c_uint64*2)()
    assert lib.ct_blocks(a,len(a),b,len(b),out,len(out))==0
    key=(len(q),tuple(q)); seq=[(d,tuple(k)) for d,k in entries]
    lo=next((i for i,x in enumerate(seq) if x>=key),len(seq))
    hi=next((i for i,x in enumerate(seq) if x>key),len(seq))
    start=lo-1 if lo>0 and entries[lo-1][0]==len(q) else lo
    assert list(out)==[start,hi], (entries,q,list(out),start,hi)
def rank(q,rows,uni,k):
    prior=sorted(range(len(uni)),key=lambda i:(-uni[i],i))[:k]
    flat=[v for r in rows for v in r]
    a=arr(C.c_uint32,flat); b=arr(C.c_uint32,q); u=arr(C.c_uint32,uni); pr=arr(C.c_uint32,prior)
    ids=(C.c_uint32*k)(); scores=(C.c_double*k)(); meta=(C.c_uint64*2)()
    rc=lib.ct_rank(a,len(a),b,len(b),u,len(u),pr,len(pr),ids,k,scores,k,meta,2)
    assert rc==0, rc
    freq={r[-2]:r[-1] for r in rows if r[:-2]==q}
    total=sum(freq.values()); assert list(meta)==[total,len(freq)]
    if q and not total: return
    def score(i):
        base=(uni[i]+.1)/13000020100.0
        return base if not q else .65*freq.get(i,0)/total+.35*base
    expected=sorted(range(len(uni)),key=lambda i:(-score(i),i))[:k]
    assert list(ids)==expected,(list(ids),expected)
    assert all(math.isclose(s,score(i),rel_tol=1e-13,abs_tol=1e-18) for s,i in zip(scores,ids))
rng=random.Random(314159)
for i in range(100):
    entries=sorted(set((n,tuple(rng.randrange(8) for _ in range(n))) for n in [1,2,3,4] for _ in range(40)))
    q=[rng.randrange(8) for _ in range(rng.randrange(1,5))]
    query_blocks(entries,q)
uni=[0]*201000
for i in range(40): uni[i]=rng.randrange(1,10000)
rank([],[],uni,8)
for j in range(12):
    q=[j%3]; rows=sorted([[a,i,rng.randrange(1,500)] for a in range(3) for i in range(5,20)])
    rank(q,rows,uni,8)
rank([99],rows,uni,8)
# Bad input shape fail-closed (length 1 not divisible by stride).
a=(C.c_uint32*1)(0); q=(C.c_uint32*1)(1); u=arr(C.c_uint32,uni); pr=(C.c_uint32*1)(1)
ids=(C.c_uint32*1)(); score=(C.c_double*1)(); meta=(C.c_uint64*2)()
assert lib.ct_rank(a,1,q,1,u,len(u),pr,1,ids,1,score,1,meta,2)==2
print('PASS synthetic: 100 block scans, 14 ranking cases, malformed stride rejected')
