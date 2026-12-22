# SPDX-License-Identifier: Apache-2.0
"""A warm, local file experiment. Include both loading and conversion in the timer."""
from array import array
import ctypes as C
import json
from pathlib import Path
from random import Random
from statistics import median
import sys
import tempfile
from time import perf_counter_ns
from snapshot import Reader

def main(out):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder).resolve() / 'synthetic.f32'
        size = 1024*1024
        path.write_bytes(Random(1639).randbytes(size))
        reader=Reader(out/'libbf16_snapshot.so')
        pair=C.CDLL(str(out/'librattle_pair.so')).rt_bf16_pair_v1
        pair.argtypes=(C.c_uint32,C.c_uint32)
        pair.restype=C.c_uint32
        def scalar():
            words=array('I')
            with path.open('rb') as f:
                words.fromfile(f,size//4)
            result=array('H')
            for i in range(0,len(words),2):
                val=pair(words[i],words[i+1])
                result.append(val & 65535)
                result.append(val >> 16)
            return result
        def bulk():
            return reader.read(path,0,size//4)
        reference=scalar()
        if bulk()!=reference:
            raise AssertionError("warmup output mismatch")
        times={'python_per_pair':[],'one_sealed_window':[]}
        runs=[('python_per_pair',scalar),('one_sealed_window',bulk)]
        for i in range(10):
            for name,fn in runs[::1 if i%2==0 else -1]:
                start=perf_counter_ns()
                result=fn()
                elapsed=perf_counter_ns()-start
                if result!=reference:
                    raise AssertionError(name)
                times[name].append(elapsed)
                del result
        summary={k:round(median(v)/1e6,3) for k,v in times.items()}
        print(json.dumps(dict(synthetic_bytes=size,trials=10,all_equal=True,
                              median_ms=summary,samples_ns=times),sort_keys=True))
if __name__=='__main__':
    main(Path(sys.argv[1]).resolve(strict=True))
