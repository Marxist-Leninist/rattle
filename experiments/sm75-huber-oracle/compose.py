# SPDX-License-Identifier: Apache-2.0
"""Replay complete synthetic grids through the checked Rattle lane library."""
import ctypes as C
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from oracle import decode, fixture
from check import require, words


def exercise(path):
    digest = sha256(path.read_bytes()).hexdigest()
    record = json.loads(path.with_name('receipt.json').read_text())
    require(record['sha256']['lanes.so'] == digest, 'mismatched local build')
    lib = C.CDLL(str(path.resolve()))
    u32,u64 = C.c_uint32,C.c_uint64
    def bind(name, result, *args):
        f = getattr(lib,'sm75_'+name)
        f.restype = result
        f.argtypes = list(args)
        return f
    blocks = bind('blocks',u64,u64)
    end = bind('word_end',u64,u64,u64,u64)
    event = bind('huber_event',u32,u64,u64,u64,u64)
    address = bind('address_end',u64,u64,u64,u64,u64)
    update = bind('store',u32,u64,u64,u64,u64,u32,u32)
    run = decode(fixture())
    sentinel = 0x7fc0a5a5
    rng = np.random.default_rng(312)
    sizes = (0,1,2,7,31,32,33,127,128,129,255,256,257,1023,1024,1025,4097)
    active = tail = checks = grids = 0
    for n in sizes:
        for delta in (2.0**-145,0.125,4.0):
            grids += 1
            z,x = rng.uniform(-8,8,(2,n)).astype(np.float32)
            if n:
                z[0],x[0] = np.float32(2.0**-149),np.float32(0)
            d = np.float32(delta)
            expected = words(np.clip(z-x,-d,d)).tolist()
            z,x,d = words(z).tolist(),words(x).tolist(),int(words(d))
            grid = blocks(n)
            require(grid==(n+127)//128, 'grid')
            result = [sentinel]*(grid*128+1)
            for block in range(grid):
                for lane in range(128):
                    i = 128*block + lane
                    live = i<n
                    stop = end(block,lane,n)
                    require(stop==(4*(i+1) if live else 0), 'stride')
                    trace = [(pc,tag) for pc in range(17) if (tag:=event(block,lane,n,pc))]
                    require(trace==([(9,1),(10,2),(15,3)] if live else []),'trace')
                    checks += 17
                    if live:
                        active += 1
                        idx = stop//4-1
                        for base in (4096,1<<32,2**64-4*n-4):
                            require(address(base,block,lane,n)==base+stop,'offset')
                        value = run(z[idx],x[idx],d)
                    else:
                        tail += 1
                        value = 0
                    result[i] = update(block,lane,n,i,result[i],value)
                    require(update(block,lane,n,i+1,sentinel,value)==sentinel,'neighbour')
            require(result==expected+[sentinel]*(len(result)-n), ('store',n,d))
    return dict(library_sha256=digest,grids=grids,active_lanes=active,tail_lanes=tail,
                instruction_event_checks=checks,mismatches=0)


if __name__=='__main__':
    print(json.dumps(exercise(Path(sys.argv[1])),indent=2))
