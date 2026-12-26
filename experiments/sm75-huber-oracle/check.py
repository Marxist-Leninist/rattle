# SPDX-License-Identifier: Apache-2.0
"""Compare the integer model with an independent vectorised FP32 reference."""
import hashlib
import itertools
import json
import sys

import numpy as np

from oracle import SIGN, SMALL, INF, MAG, decode, fixture, pack, units


def require(cond, info):
    if not cond:
        raise AssertionError(info)


def words(values):
    return np.asarray(values, dtype=np.float32).view(np.uint32)


def compare(run, z, x, d):
    with np.errstate(over='ignore'):
        expected = np.clip(z-x, -d, d).view(np.uint32)
    dz, dx = words(z).tolist(), words(x).tolist()
    bound = int(words(d))
    for k, (a,b,want) in enumerate(zip(dz,dx,expected.tolist(),strict=True)):
        got = run(a,b,bound)
        if got != want:
            raise AssertionError([k,hex(a),hex(b),hex(bound),hex(got),hex(want)])
    return len(dz)


def replay(run):
    # Reproduce the input stream from the earlier live.py hardware run.
    rng = np.random.default_rng(12345)
    count = 0
    for delta in (0.125,0.75,1.0,4.0,2.0**-145):
        for n in (1,2,7,31,32,33,127,128,129,255,256,257,1025,8191,65537):
            span = ((n+127)//128)*128
            x = rng.uniform(-4,4,span).astype(np.float32)
            z = rng.uniform(-4,4,span).astype(np.float32)
            d = np.float32(delta)
            if n >= 7:
                x[:7] = 0
                z[:7] = [0,d,-d,np.nextafter(d,np.float32(0)),np.nextafter(-d,np.float32(0)),
                         np.nextafter(d,np.float32(8)),np.nextafter(-d,np.float32(-8))]
            if n >= 31:
                tiny, normal = np.float32(2.0**-149), np.float32(2.0**-126)
                x[7:15] = [0,0,tiny,-tiny,normal,-normal,0,-0.0]
                z[7:15] = [tiny,-tiny,0,0,normal+tiny,-normal-tiny,-0.0,0]
            count += compare(run,z[:n],x[:n],d)
    require(count == 380055, count)
    return count


def boundaries(run):
    one = 0x3f800000
    # Half-ULP ties on even and odd significands, followed by carry into 2.
    half = units(0x33800000)
    for word,rounded in [(one,one),(one+1,one+2),(0x3fffffff,0x40000000)]:
        for sign in (0,SIGN):
            require(pack(units(word)+half)==rounded,'tie')
            require(run(sign|word,(sign^SIGN)|0x33800000,INF-1)==sign|rounded,'FADD tie')
    pos = [0,1,2,SMALL-1,SMALL,SMALL+1,0x33800000,one-1,one,one+1,0x3fffffff,INF-2,INF-1]
    vals = pos + [SIGN|w for w in pos]
    z,x = np.array(list(itertools.product(vals,repeat=2)),dtype=np.uint32).view(np.float32).T
    checked = sum(compare(run,z,x,np.uint32(d).view(np.float32)) for d in pos[1:])
    rng = np.random.default_rng(20261226)
    pairs = rng.integers(0,1<<32,(2,65536),dtype=np.uint32)
    pairs[(pairs & MAG)>=INF] = INF-1
    z,x = pairs.view(np.float32)
    checked += compare(run,z,x,np.uint32(INF-1).view(np.float32))
    return checked+6


def negatives(code, run):
    for bad in [(INF,0,1),(0,0xff800000,1),(0x7fc00000,1,1),(0,1,0),
                (0,1,SIGN),(0,1,INF),(0,1,INF+1),(True,0,1),(-1,0,1),(1<<32,0,1)]:
        try:
            run(*bad)
        except ValueError:
            continue
        raise AssertionError(bad)
    changed = []
    refused = 0
    for bit in range(len(code)*8):
        mut = bytearray(code)
        mut[bit//8] ^= 1 << (bit%8)
        try:
            altered = decode(mut)
        except ValueError:
            refused += 1
            continue
        witnesses = [(1,0,16),(0,1,16),(0x3f800000,0,0x3e800000),(SIGN|0x3f800000,0,0x3e800000)]
        witness = next((w for w in witnesses if altered(*w) != run(*w)),None)
        require(witness is not None,bit)
        changed.append(dict(slot=bit//128,bit=bit%128,input_words=witness,
                            baseline=run(*witness),altered=altered(*witness)))
    require(len(changed)==6 and refused==2170, (len(changed),refused))
    return {'changed':changed,'out_of_grammar':refused,'invalid_inputs':10}


if __name__ == '__main__':
    code = fixture(*sys.argv[1:])
    run = decode(code)
    result = dict(text_sha256=hashlib.sha256(code).hexdigest(),numpy=np.__version__,
                  controls=negatives(code,run),extra=boundaries(run),replay=replay(run),mismatches=0)
    print(json.dumps(result,indent=2))
