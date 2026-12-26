"""np_check2.py - verifier's numpy cross-check of the rebuilt f16conv.so. NaN inputs are excluded everywhere.
 A. numpy's own conversions (np.float16 <-> np.float32 astype; probed beforehand: numpy's astype does not quiet a
    signalling NaN, so it is numpy's software conversion and not the F16C instruction):
      widen and round trip on all 65,536 halves less the NaNs;
      narrow on EVERY pattern whose exponent field is 96..150 (both signs: all results that round, all subnormal
      results, and both boundaries with a margin), and on every 61st pattern of all other non-NaN patterns.
 B. a by-value model in float64 that uses no half conversion at all (a pattern's value from its bit fields; narrowing
    is rint(), ties to even, of the value in units of the half's ulp):
      widen on all halves; narrow on every pattern with exponent field 100..115 or 140..144, on every 13th pattern
      with exponent field 116..139, and on the strided patterns of A outside 96..150.
usage: np_check2.py SHIM.so F16CONV.so OUT.json"""
import ctypes, json, sys, time
import numpy as np
shim = ctypes.CDLL(sys.argv[1]); lib_path = sys.argv[2]; out_path = sys.argv[3]
assert shim.shim_open(lib_path.encode()) == 0
for name in ('shim_narrow', 'shim_roundtrip', 'shim_widen'):
    getattr(shim, name).argtypes = [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_void_p]; getattr(shim, name).restype = ctypes.c_uint64
shim.shim_narrow_list.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p]; shim.shim_narrow_list.restype = ctypes.c_uint64
t0 = time.time(); res = {'library': lib_path, 'numpy': np.__version__}
np.seterr(all='ignore')
probe = np.array([0x7F802000, 0x7F800001], np.uint32).view(np.float32).astype(np.float16).view(np.uint16)
res['numpy_astype_of_signalling_nan_7F802000_7F800001'] = [hex(int(v)) for v in probe]
res['numpy_astype_is_software_not_f16c'] = [int(v) for v in probe] == [0x7C01, 0x7C01]

h = np.arange(65536, dtype=np.uint32).astype(np.uint16); hf = h.view(np.float16); h_ok = ~np.isnan(hf)
got_w = np.empty(65536, np.uint32); hi_w = shim.shim_widen(0, 65536, got_w.ctypes.data)
got_r = np.empty(65536, np.uint16); hi_r = shim.shim_roundtrip(0, 65536, got_r.ctypes.data)
ref_w = hf.astype(np.float32).view(np.uint32); ref_r = hf.astype(np.float32).astype(np.float16).view(np.uint16)
res['A_widen'] = {'compared': int(h_ok.sum()), 'nan_excluded': int((~h_ok).sum()), 'mismatch': int(((ref_w != got_w) & h_ok).sum()), 'results_with_high_bits': int(hi_w)}
res['A_roundtrip'] = {'compared': int(h_ok.sum()), 'nan_excluded': int((~h_ok).sum()), 'mismatch': int(((ref_r != got_r) & h_ok).sum()),
                      'library_not_unchanged': int(((got_r != h) & h_ok).sum()), 'numpy_not_unchanged': int(((ref_r != h) & h_ok).sum()), 'results_with_high_bits': int(hi_r)}

def value32(pat):
    s = (pat >> np.uint32(31)).astype(np.float64); e = ((pat >> np.uint32(23)) & np.uint32(255)).astype(np.int64); f = (pat & np.uint32(8388607)).astype(np.float64)
    mag = np.where(e == 0, np.ldexp(f, -149), np.ldexp(8388608.0 + f, e - 150))
    return s, np.where(e == 255, np.inf, mag)
def narrow_by_value(pat):
    s, a = value32(pat)
    _, ex = np.frexp(a)                                   # a = m * 2^ex with 0.5 <= m < 1 (0 and inf give ex = 0)
    E = np.maximum(ex - 1, -14)                           # exponent of the binade, at least the subnormal one
    n = np.rint(np.ldexp(a, 10 - E))                      # the value in units of the ulp 2^(E-10), rounded half to even
    v = np.ldexp(n, E - 10)
    big = ~(v < 65536.0)
    v2 = np.where(big, 1.0, v)
    _, ex2 = np.frexp(v2); E2 = ex2 - 1
    normal = v2 >= 2.0 ** -14
    bits = np.where(normal, ((E2 + 15) << 10) + (np.ldexp(v2, 10 - E2).astype(np.int64) - 1024), np.ldexp(v2, 24).astype(np.int64))
    bits = np.where(big, 31744, bits)
    return (bits + (s.astype(np.int64) << 15)).astype(np.uint16)

CH = 1 << 22; base = np.arange(CH, dtype=np.uint32)
A = {'compared': 0, 'mismatch': 0, 'results_with_high_bits': 0, 'first_mismatches': []}
B = {'compared': 0, 'mismatch': 0, 'first_mismatches': []}
S = {'compared': 0, 'nan_skipped_chunks': 0, 'mismatch_numpy': 0, 'mismatch_by_value': 0}
got = np.empty(CH, np.uint16)
for c in range(1 << 10):
    start = c << 22; efield = (start >> 23) & 255
    if 96 <= efield <= 150:
        pat = base + np.uint32(start); fl = pat.view(np.float32)
        A['results_with_high_bits'] += int(shim.shim_narrow(start, CH, got.ctypes.data))
        ref = fl.astype(np.float16).view(np.uint16)
        nbad = int(np.count_nonzero(ref != got)); A['compared'] += CH; A['mismatch'] += nbad
        if nbad and len(A['first_mismatches']) < 10:
            for i in np.flatnonzero(ref != got)[:3]: A['first_mismatches'].append([int(pat[i]), int(got[i]), int(ref[i])])
        if 100 <= efield <= 144:
            sl = slice(None) if (efield <= 115 or efield >= 140) else slice(None, None, 13)
            p2, g2 = pat[sl], got[sl]; refv = narrow_by_value(p2); badv = refv != g2
            B['compared'] += int(p2.size); B['mismatch'] += int(np.count_nonzero(badv))
            if badv.any() and len(B['first_mismatches']) < 10:
                for i in np.flatnonzero(badv)[:3]: B['first_mismatches'].append([int(p2[i]), int(g2[i]), int(refv[i])])
    else:
        pat = np.ascontiguousarray(base[::61] + np.uint32(start)); fl = pat.view(np.float32)
        if efield == 255:                                     # keep only the two infinities of this chunk, drop NaNs
            pat = pat[(pat & np.uint32(8388607)) == 0]; fl = pat.view(np.float32); S['nan_skipped_chunks'] += 1
        if pat.size:
            g = np.empty(pat.size, np.uint16); A['results_with_high_bits'] += int(shim.shim_narrow_list(pat.ctypes.data, pat.size, g.ctypes.data))
            S['compared'] += int(pat.size); S['mismatch_numpy'] += int(np.count_nonzero(fl.astype(np.float16).view(np.uint16) != g))
            S['mismatch_by_value'] += int(np.count_nonzero(narrow_by_value(pat) != g))
    if c % 64 == 63: print('narrow chunk', c + 1, 'of 1024', round(time.time() - t0, 1), 's', flush=True)
res['A_narrow_every_pattern_exponent_96_to_150'] = A
res['B_narrow_by_value_exponent_100_to_144'] = B
res['narrow_every_61st_pattern_elsewhere_numpy_and_by_value'] = S

hs = (h >> 15).astype(np.float64); he = ((h >> 10) & 31).astype(np.int64); hfr = (h & 1023).astype(np.float64)
hmag = np.where(he == 0, np.ldexp(hfr, -24), np.ldexp(1024.0 + hfr, he - 25)); hmag = np.where(he == 31, np.inf, hmag)
ws, wmag = value32(got_w)
res['B_widen_by_value'] = {'compared': int(h_ok.sum()), 'value_or_sign_differs': int((((wmag != hmag) | (ws != hs)) & h_ok).sum())}
res['seconds'] = round(time.time() - t0, 1)
tot = (res['A_widen']['mismatch'] + res['A_roundtrip']['mismatch'] + res['A_roundtrip']['library_not_unchanged'] + A['mismatch'] + B['mismatch'] + S['mismatch_numpy'] + S['mismatch_by_value']
       + res['B_widen_by_value']['value_or_sign_differs'] + int(hi_w) + int(hi_r) + A['results_with_high_bits'])
res['all_equal'] = tot == 0
json.dump(res, open(out_path, 'w'), indent=1)
print('DONE', json.dumps({k: v for k, v in res.items() if k != 'library'})[:1800])
