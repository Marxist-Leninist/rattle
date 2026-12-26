# SPDX-License-Identifier: Apache-2.0
"""Differential tests against independent Python integer and byte-range oracles."""
import ctypes as C
import json
import random
from pathlib import Path
import sys

U, W = C.c_uint64, C.c_uint32
M, N, B = 2**64-1, 2**31-1, 2**24
lib = C.CDLL(str(Path(sys.argv[1]).resolve()))
counts = {}

def bind(name, ret, *args):
    f = getattr(lib,'sm75_'+name)
    f.argtypes, f.restype = args, ret
    counts[name] = 0
    def check(expected,*x):
        result = f(*x)
        if result != expected:
            raise RuntimeError((name,x,result,expected))
        counts[name] += 1
    return check

grid = bind('blocks',U,U)
word = bind('word_end',U,U,U,U)
event = bind('huber_event',W,U,U,U,U)
store = bind('store',W,U,U,U,U,W,W)
end = bind('address_end',U,U,U,U,U)
rng = random.Random(20261226)
def case(n,b,t):
    i = b*128+t
    active = n<=N and t<128 and i<n
    stop = (i+1)*4 if active else 0
    word(stop,b,t,n)
    for pc in (0,5,8,9,10,11,14,15,16,M):
        event({9:1,10:2,15:3}.get(pc,0) if active else 0,b,t,n,pc)
    for target in (i & M, (i+1) & M, M):
        old = rng.getrandbits(32)
        new = old ^ 0xffffffff
        store(new if active and i==target else old,b,t,n,target,old,new)
    for base in (0,4096,max(0,M-n*4),max(0,M-n*4+1),M):
        end(base+stop if active and base+n*4<=M else 0,base,b,t,n)

lengths = list(range(260)) + [1024,65535,2**30,2**30+1,N-1,N,N+1,M]
for n in lengths:
    blocks = -(-n//128) if n<=N else 0
    grid(blocks,n)
    for b in sorted({0,1,max(0,blocks-1),blocks,B-1,B,M}):
        for t in (0,1,31,32,63,64,126,127,128,M):
            case(n,b,t)
    if n <= 259:
        hits = [0]*n
        for b in range(blocks):
            for t in range(128):
                addr = lib.sm75_word_end(b,t,n)
                if addr:
                    if addr%4 or addr>4*n:
                        raise RuntimeError('invalid byte span')
                    hits[addr//4-1] += 1
        if hits != [1]*n:
            raise RuntimeError('incomplete or duplicated coverage')
for _ in range(4096):
    n = rng.randint(1,N)
    grid(-(-n//128),n)
    b,t = divmod(rng.randrange(n+129),128)
    case(n,b,t)
print(json.dumps(dict(comparisons=counts,total=sum(counts.values()),complete_grids=260,mismatches=0)))
