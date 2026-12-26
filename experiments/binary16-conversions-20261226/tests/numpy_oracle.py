#!/usr/bin/env python3
"""numpy_oracle.py - a second oracle for the library built by the pipeline: numpy's own conversions.

    python3 -B numpy_oracle.py [./f16conv.so] [numpy_oracle.json]

The library file is loaded with ctypes (dlopen). numpy converts the same bit patterns through
np.float16 / np.float32 views and astype. NaN inputs are left out (numpy does not promise a
NaN payload); every other pattern is compared on all bits.
  f16_widen      all 65,536 binary16 patterns that are not NaN
  f16_roundtrip  the same patterns: must come back unchanged, and numpy's float16 -> float32 -> float16 too
  f16_narrow     5,000,000 uniformly random binary32 patterns that are not NaN (fixed seed)
  extra          5,000,000 more with the exponent drawn from 100..144, where rounding and subnormals live
"""
import ctypes, hashlib, json, os, sys, time
import numpy as np

path = sys.argv[1] if len(sys.argv) > 1 else './f16conv.so'
out_name = sys.argv[2] if len(sys.argv) > 2 else 'numpy_oracle.json'
lib = ctypes.CDLL(path)
fns = {}
for name in ('f16_widen', 'f16_narrow', 'f16_roundtrip'):
    f = getattr(lib, name); f.argtypes = [ctypes.c_uint64]; f.restype = ctypes.c_uint64; fns[name] = f
# the file that the loaded code is really mapped from
mapped = sorted({line.split()[-1] for line in open('/proc/self/maps') if line.rstrip().endswith(os.path.basename(path))})
assert len(mapped) == 1 and os.path.samefile(mapped[0], path), mapped
blob = open(mapped[0], 'rb').read()


def library(name, values):
    f = fns[name]
    return np.fromiter((f(v) for v in values.tolist()), dtype=np.uint64, count=len(values))


def compare(name, inputs, got, want):
    bad = np.flatnonzero(got != want)
    return {'compared': int(len(inputs)), 'mismatches': int(len(bad)),
            'first_mismatches': [{'input': hex(int(inputs[i])), 'library': hex(int(got[i])), 'numpy': hex(int(want[i]))} for i in bad[:10]]}


begin = time.time()
report = {'library': {'file': os.path.basename(mapped[0]), 'bytes': len(blob), 'sha256': hashlib.sha256(blob).hexdigest(), 'loaded_with': 'ctypes.CDLL (dlopen)'},
          'oracle': 'numpy %s: uint16 -> float16 view -> astype(float32) -> uint32 view, and uint32 -> float32 view -> astype(float16) -> uint16 view' % np.__version__,
          'nan_inputs_excluded': True}

# ---- all halves
halves = np.arange(65536, dtype=np.uint16)
not_nan16 = ~((((halves >> 10) & 31) == 31) & ((halves & 1023) != 0))
h = halves[not_nan16]
with np.errstate(all='ignore'):
    wide = h.view(np.float16).astype(np.float32)
    want_widen = wide.view(np.uint32).astype(np.uint64)
    want_back = wide.astype(np.float16).view(np.uint16).astype(np.uint64)
report['f16_widen'] = compare('f16_widen', h, library('f16_widen', h.astype(np.uint64)), want_widen)
rt = library('f16_roundtrip', h.astype(np.uint64))
report['f16_roundtrip'] = compare('f16_roundtrip', h, rt, want_back)
report['f16_roundtrip']['not_returned_unchanged'] = int(np.count_nonzero(rt != h.astype(np.uint64)))
report['f16_roundtrip']['numpy_round_trip_not_unchanged'] = int(np.count_nonzero(want_back != h.astype(np.uint64)))


# ---- random floats
def narrow_check(patterns):
    e, f = (patterns >> 23) & 255, patterns & 0x7FFFFF
    p = patterns[~((e == 255) & (f != 0))]
    with np.errstate(all='ignore'):
        want = p.view(np.float32).astype(np.float16).view(np.uint16).astype(np.uint64)
    row = compare('f16_narrow', p, library('f16_narrow', p.astype(np.uint64)), want)
    e = (p >> 23) & 255
    row['drawn'] = int(len(patterns)); row['nan_inputs_excluded'] = int(len(patterns) - len(p))
    row['inputs_by_case'] = {'infinity': int(np.count_nonzero(e == 255)), 'too_big': int(np.count_nonzero((e >= 143) & (e <= 254))),
                             'normal': int(np.count_nonzero((e >= 113) & (e <= 142))), 'subnormal_result': int(np.count_nonzero((e >= 102) & (e <= 112))),
                             'too_small': int(np.count_nonzero(e <= 101))}
    return row


rng = np.random.default_rng(20261226)
uniform = rng.integers(0, 2 ** 32, size=5_000_000, dtype=np.uint64).astype(np.uint32)
report['f16_narrow'] = narrow_check(uniform)
report['f16_narrow']['sample'] = '5,000,000 uniformly random 32-bit patterns, numpy default_rng(20261226)'
sign = rng.integers(0, 2, size=5_000_000, dtype=np.uint64)
expo = rng.integers(100, 145, size=5_000_000, dtype=np.uint64)
frac = rng.integers(0, 2 ** 23, size=5_000_000, dtype=np.uint64)
report['extra_f16_narrow_near_the_half_range'] = narrow_check(((sign << 31) | (expo << 23) | frac).astype(np.uint32))
report['extra_f16_narrow_near_the_half_range']['sample'] = '5,000,000 patterns with random sign and fraction and exponent field uniform in 100..144'

report['all_equal'] = all(report[k]['mismatches'] == 0 for k in ('f16_widen', 'f16_roundtrip', 'f16_narrow', 'extra_f16_narrow_near_the_half_range')) \
    and report['f16_roundtrip']['not_returned_unchanged'] == 0
report['seconds'] = round(time.time() - begin, 1)
with open(out_name, 'w') as fh:
    json.dump(report, fh, indent=2); fh.write('\n')
print(json.dumps({k: (v if not isinstance(v, dict) else {a: b for a, b in v.items() if a in ('compared', 'mismatches', 'sha256')}) for k, v in report.items()}))
