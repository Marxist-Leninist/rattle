# SPDX-License-Identifier: Apache-2.0
"""Independent integer oracle and paired in-process timing for ready-to-use buffers."""
import ctypes as C
import random, time, statistics
U = C.c_uint64
Vector = C.c_uint32 * 1024

def open_library(path):
    dll = C.CDLL(str(path))
    for name, n in [('binary_dot',4), ('binary_extra_slot',2), ('reuse_bytes',2), ('margin_ok',3)]:
        f = getattr(dll,name)
        f.argtypes, f.restype = [U]*n, U
    dll.sum1024.argtypes, dll.sum1024.restype = [C.POINTER(Vector)], U
    return dll

def check(path):
    lib = open_library(path)
    r = random.Random(85141)
    M = 2**64-1
    ntests = 0
    for n in (0, 1, 7, 31, 32, 128, 1024, 8192, 24576, 32768):
        for pattern in range(9):
            q = [r.randint(-128,127) if pattern > 2 else (-128,0,127)[pattern] for _ in range(n)]
            w = [r.choice((-1,1)) if pattern > 4 else (-1,1,-1,1,-1)[pattern] for _ in range(n)]
            p = w.count(1)
            s = sum(x+128 for x,y in zip(q,w) if y==1)
            t = sum(x+128 for x in q)
            actual = lib.binary_dot(n,p,s,t)
            assert actual-128*n == sum(x*y for x,y in zip(q,w))
            ntests += 1
    for _ in range(5000):
        n = r.randint(0,32768)
        p = r.randint(0,n)
        s = r.randint(0,255*p)
        t = s+r.randint(0,255*(n-p))
        assert lib.binary_dot(n,p,s,t)-128*n == (s-128*p)-(t-s-128*(n-p))
        ntests += 1
    for tup in [(32769,0,0,0),(1,2,0,0),(1,1,256,256),(1,1,1,0),(2,1,0,256),(1,0,0,M),(M,M,M,M)]:
        assert lib.binary_dot(*tup) == 2**32
        ntests += 1
    slots = [lib.binary_extra_slot(k,j) for k in range(3) for j in range(40)]
    assert slots == list(range(560,680))
    for a,b in [(0,40),(3,1),(M,0),(0,M)]: assert lib.binary_extra_slot(a,b)==680
    for p in (0,1,742*2**20,2**32-1,2**32,2**32+1,M):
        for k in (0,1,2,3,4,M):
            assert lib.reuse_bytes(p,k)==(p*k if p<=2**32 and k<=3 else 0)
    nmargin = 0
    for _ in range(2500):
        neg, gap = r.randint(0,2**40),r.randint(0,2**40)
        for pos in [0,neg+gap+511,neg+gap+512,neg+gap+513,2**42,2**42+1,M]:
            assert lib.margin_ok(pos,neg,gap) == (pos<=2**42 and pos>neg+gap+512)
            nmargin += 1
    assert lib.margin_ok(2**42,M,0)==lib.margin_ok(2**42,0,M)==0
    for i in range(320):
        x = ([0,2**32-1][i:i+1]*1024 if i < 2 else [r.getrandbits(32) for _ in range(1024)])
        assert lib.sum1024(Vector(*x)) == sum(x)
    # Timing is intentionally separate from proof and pass/fail criteria.
    buf = Vector(*x)
    fn = lib.sum1024
    def bench(f, v, n=4000):
        t = time.perf_counter_ns()
        for _ in range(n): f(v)
        return (time.perf_counter_ns()-t)/n
    a,b = [],[]
    for i in range(13):
        if i%2:
            a.append(bench(sum,x));b.append(bench(fn,buf))
        else:
            b.append(bench(fn,buf));a.append(bench(sum,x))
    x1,x2 = statistics.median(a),statistics.median(b)
    return dict(integer_tests=ntests, slot_tests=124, bytes_tests=42, margin_tests=nmargin+2, sum_tests=320,
                prepared_vector_cpu_ns=dict(python_sum=round(x1,1),rattle_ctypes=round(x2,1),ratio=round(x1/x2,2),paired=13,repeats=4000))
