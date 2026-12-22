# SPDX-License-Identifier: Apache-2.0
"""Check a packed argument fixture, kept separate from the production of the bridge."""
import ctypes as C
import json
from pathlib import Path
import sys

def check(path):
    f=C.CDLL(str(path.resolve(strict=True))).rt_bf16_pair_v1
    f.argtypes=[C.c_uint64]
    f.restype=C.c_uint32
    return [f'{f(x):08x}' for x in [0xffffffff00000000,0x3f8180007fc08000,0x3f81ffff3f818000]]

root=Path(sys.argv[1])
expected=['7fc00000','3f827fc0','3f823f82']
results={k:check(root/k/'libpacked.so') for k in ('baseline','optimized')}
print(json.dumps({'expected':expected,**results},sort_keys=True))
if results['baseline']!=expected:
    raise SystemExit(2)
if results['optimized']!=expected:
    raise SystemExit(1)
