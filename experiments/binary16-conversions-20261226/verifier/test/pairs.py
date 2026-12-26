"""Verifier's hand-derived input/output pairs (worked out from the specification text, typed in hex by hand),
checked against the rebuilt f16conv.so with ctypes. Nothing here computes an expected value."""
import ctypes, sys, json
lib = ctypes.CDLL(sys.argv[1])
for n in ('f16_widen', 'f16_narrow', 'f16_roundtrip'):
    getattr(lib, n).argtypes = [ctypes.c_uint64]; getattr(lib, n).restype = ctypes.c_uint64
WIDEN = [
 ('0000', '00000000', '+0'),
 ('8000', '80000000', '-0: zero keeps its sign'),
 ('0005', '34A00000', 'subnormal f=5, top bit j=2: 105*2^23 + 1*2^21'),
 ('83FF', 'B87FC000', 'negative largest subnormal, j=9: 2^31 + 112*2^23 + 511*2^14'),
 ('0200', '38000000', 'subnormal f=512 exactly 2^9: 112*2^23'),
 ('00AB', '372B0000', 'subnormal f=171, j=7: 110*2^23 + 43*2^16'),
 ('0400', '38800000', 'smallest normal: (1+112)*2^23'),
 ('3E00', '3FC00000', '1.5: e=15, f=512: 127*2^23 + 512*8192'),
 ('FBFF', 'C77FE000', '-65504: 2^31 + 142*2^23 + 1023*8192'),
 ('FC00', 'FF800000', '-infinity'),
 ('7DFF', '7FFFE000', 'signalling NaN f=511: quiet bit forced, payload 511*8192'),
 ('FF55', 'FFEAA000', 'negative quiet NaN f=853: payload (853 mod 512)=341 -> 341*8192'),
 ('10000008001', 'B3800000', 'argument with a bit above 2^16: reduced to 8001 (negative smallest subnormal)'),
]
NARROW = [
 ('80000000', '8000', '-0 (e=0: too small, sign kept)'),
 ('7F800000', '7C00', '+infinity'),
 ('FF800001', 'FE00', 'negative signalling NaN, f=1: payload (1 div 8192)=0, quiet bit forced'),
 ('7FFFFFFF', '7FFF', 'NaN, all payload bits: (8388607 div 8192) mod 512 = 511'),
 ('7F812000', '7E09', 'signalling NaN f=73728: payload 9'),
 ('47800000', '7C00', '65536.0: e=143, too big'),
 ('C7800000', 'FC00', '-65536.0: too big, negative'),
 ('7F7FFFFF', '7C00', 'largest finite float: e=254, too big'),
 ('477FEFFF', '7BFF', 'e=142, f=8384511: q=1023, r=4095 < half: down, largest finite half'),
 ('C77FF000', 'FC00', '-65520: e=142, q=1023, r=4096 tie, q odd: up to 1024, carry gives -infinity'),
 ('40490FDB', '4248', 'pi: e=128, f=4788187: q=584, r=4059 < 4096: rounds down'),
 ('402DF854', '4170', 'e: e=128, f=3012692: q=367, r=6228 > 4096: rounds up to 368'),
 ('3DCCCCCD', '2E66', '0.1: e=123, f=5033165: q=614, r=3277: down'),
 ('40005000', '4002', 'tie, q=2 even: stays'),
 ('40007000', '4004', 'tie, q=3 odd: up to 4'),
 ('3FFFF000', '4000', 'tie at q=1023 odd: up to 1024, carries into the exponent (2.0)'),
 ('38000000', '0200', '2^-15: e=112, divisor 2^14, m=8388608: q=512 exactly'),
 ('36060000', '0022', 'e=108, divisor 2^18, m=8781824: q=33, r=half, q odd: up to 34'),
 ('360A0000', '0022', 'e=108, m=9043968: q=34, r=half, q even: stays 34'),
 ('34C00000', '0006', 'e=105, divisor 2^21, m=12582912: q=6 exactly'),
 ('34D00001', '0007', 'e=105, m=13631489: q=6, r=half+1: up to 7'),
 ('34D00000', '0006', 'e=105: q=6, r=half, q even: stays 6'),
 ('34B00000', '0006', 'e=105, m=11534336: q=5, r=half, q odd: up to 6'),
 ('387FF000', '0400', 'e=112, m=16773120: q=1023, r=12288 > 8192: up to 1024 = smallest normal'),
 ('B87FDFFF', '83FF', 'e=112, m=16769023: q=1023, r=8191 < 8192: down, negative largest subnormal'),
 ('33000000', '0000', '2^-25: e=102, divisor 2^24: q=0, r=half, q even: zero'),
 ('B3000001', '8001', 'e=102, f=1: r > half: up to 1, negative'),
 ('337FFFFF', '0001', 'e=102, f=8388607: q=0, r > half: 1'),
 ('33800000', '0001', '2^-24: e=103, divisor 2^23: q=1 exactly'),
 ('32FFFFFF', '0000', 'e=101: too small'),
 ('007FFFFF', '0000', 'largest float subnormal (e=0): too small'),
 ('13FC00000', '3E00', 'argument with a bit above 2^32: reduced to 3FC00000 = 1.5'),
]
ROUNDTRIP = [
 ('0000', '0000', '+0'),
 ('8000', '8000', '-0'),
 ('0155', '0155', 'subnormal 341: widen 37AA8000, narrow e=111 divisor 2^15: q=341 exactly'),
 ('7BFF', '7BFF', 'largest finite half'),
 ('FC00', 'FC00', '-infinity'),
 ('7E00', '7E00', 'quiet NaN stays'),
 ('7C01', '7E01', 'signalling NaN comes back quiet'),
 ('FDFF', 'FFFF', 'negative signalling NaN f=511: comes back with quiet bit, payload kept'),
 ('ABCDEF0123453555', '3555', 'argument with bits above 2^16: reduced to 3555'),
]
bad = 0; rows = []
for fn, table in (('f16_widen', WIDEN), ('f16_narrow', NARROW), ('f16_roundtrip', ROUNDTRIP)):
    for a, w, note in table:
        got = getattr(lib, fn)(int(a, 16)); ok = got == int(w, 16); bad += not ok
        rows.append({'fn': fn, 'arg': a, 'want': w, 'got': '%X' % got, 'ok': ok, 'note': note})
        if not ok: print('FAIL', fn, a, 'want', w, 'got %X' % got, note)
print('pairs:', len(rows), 'widen', len(WIDEN), 'narrow', len(NARROW), 'roundtrip', len(ROUNDTRIP), 'failed:', bad)
json.dump({'library': sys.argv[1], 'pairs': len(rows), 'failed': bad, 'rows': rows}, open(sys.argv[2], 'w'), indent=1)
