#!/usr/bin/env python3
"""Independent native boundary replay; exact Python integers are the oracle."""
import argparse
import ctypes as C
import hashlib
import json
from pathlib import Path
import random

ROOT=Path(__file__).resolve().parents[1]
U16=C.c_uint16
U64=C.c_uint64

class GuardedOutput(C.Structure):
    _fields_=[('before',U64*2),('out',U64*3),('after',U64*2)]

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--library',type=Path,default=ROOT/'build/libprefix_moments.so')
    ap.add_argument('--out',type=Path,default=ROOT/'build/native_check.json')
    a=ap.parse_args()
    lib=C.CDLL(str(a.library.resolve()))
    f=lib.rattle_prefix_moments
    f.argtypes=[C.POINTER(U16),U64,C.POINTER(U64)]
    f.restype=C.c_uint8
    rng=random.Random(20261226)
    counts={}
    trace=hashlib.sha256()
    gram_checks=0

    def check(category,values,n):
        nonlocal gram_checks
        assert len(values)==64
        data=(U16*64)(*values)
        data_bytes=bytes(data)
        before=[rng.getrandbits(64),rng.getrandbits(64)]
        after=[rng.getrandbits(64),rng.getrandbits(64)]
        old=[rng.getrandbits(64) for _ in range(3)]
        guard=GuardedOutput((U64*2)(*before),(U64*3)(*old),(U64*2)(*after))
        valid=n<=64 and all(x<=512 for x in values[:n])
        expected=[n,sum(values[:n]),sum(x*x for x in values[:n])] if valid else old
        status=int(f(data,n,guard.out))
        actual=list(guard.out)
        assert status==int(valid),(category,n,status,valid)
        assert actual==expected,(category,n,actual,expected)
        assert list(guard.before)==before and list(guard.after)==after,'Output canary modified'
        assert bytes(data)==data_bytes,'Read-only input modified'
        if valid:
            count,total,squares=actual
            assert total*total<=count*squares
            assert total<=512*count and squares<=262144*count
            gram_checks+=1
        counts[category]=counts.get(category,0)+1
        trace.update(n.to_bytes(8,'little')+data_bytes+bytes([status]))
        for word in actual:trace.update(word.to_bytes(8,'little'))

    for value in (0,1,255,256,511,512):
        for n in range(65):check('constant_all_lengths',[value]*64,n)
    base=[(i*71)%513 for i in range(64)]
    for position in range(64):
        for value in range(513):
            values=base.copy();values[position]=value
            check('every_value_at_every_position',values,position+1)
    for position in range(64):
        for bad in (513,514,1023,32768,65535):
            values=base.copy();values[position]=bad
            for n in range(65):check('invalid_value_prefix_boundary',values,n)
    for n in (65,66,127,128,255,256,2**16,2**32-1,2**32,2**63-1,2**63,2**64-2,2**64-1):
        for values in ([0]*64,[512]*64,[65535]*64):check('invalid_uint64_lengths',values,n)
    for _ in range(4096):
        values=[rng.randrange(513) for _ in range(64)]
        if rng.randrange(3)==0:values[rng.randrange(64)]=rng.randrange(513,65536)
        check('seeded_mixed_arrays',values,rng.randrange(70))

    result={'passed':True,'native_calls':sum(counts.values()),'case_counts':counts,
            'valid_gram_checks':gram_checks,'oracle':'Independent Python exact integer sums and squares',
            'seed':20261226,'input_unchanged':True,'out_of_range_preserves_all_output':True,
            'output_canaries_unchanged':True,'case_trace_sha256':trace.hexdigest(),
            'source_sha256':hashlib.sha256((ROOT/'src/lib.rt').read_bytes()).hexdigest(),
            'library_sha256':hashlib.sha256(a.library.read_bytes()).hexdigest(),
            'scope':'Executable replay, not exhaustive memory-model or physical-machine proof'}
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
