#!/usr/bin/env python3
"""gen_f16.py - writes f16conv.rt, the Rattle source of the binary16 <-> binary32 library.

usage: python3 -B gen_f16.py [--stage 1|2|3|4] [--out f16conv.rt]

  stage 1  rne13, widen_normal, narrow_normal                    (normal numbers only)
  stage 2  + rne14..rne24, widen_subnormal, narrow_subnormal     (subnormals)
  stage 3  + widen16, narrow32 and the three total exports       (zeros, infinities, NaNs)
  stage 4  + the round-trip theorem on f16_roundtrip             (the delivered source)

The generator only writes text. It evaluates no conversion: every expected value in the
self-test was worked out by hand from the specification and is typed below in hex; the
generator merely prints those numbers in decimal. Every arithmetic fact in the generated
file is checked by the prover when the file is built, not here.
"""
import argparse

EQ, AND, IMP, LE = '\u2261', '\u00d7', '\u2192', '\u2264'
P23, P31, P32 = 8388608, 2147483648, 4294967296


def fn(sig, clauses, body, requires=None, export=False):
    lines = ['#[total]']
    if export:
        lines.append('#[unsafe(no_mangle)]')
    lines.append(('pub extern "C" fn ' if export else 'fn ') + sig)
    if requires:
        lines.append('    requires { ' + requires + ' }')
    for name, text in clauses:
        lines.append('    ensures ' + name + ' { ' + text + ' }')
    lines.append('{')
    lines.append(body.rstrip('\n'))
    lines.append('}')
    return '\n'.join(lines) + '\n'


# ---------------------------------------------------------------- rounding

def rne(k):
    """Round m / 2^k to nearest, ties to even, for one literal k."""
    d, half = 1 << k, 1 << (k - 1)
    clauses = [
        ('low', f'result * {d} {LE} m + {half}'),
        ('high', f'm {LE} result * {d} + {half}'),
        ('tie', f'm % {d} {EQ} {half} {IMP} result % 2 {EQ} 0'),
    ]
    body = f'''    let q = m / {d};
    let r = m % {d};
    if r > {half} {{
        q + 1
    }} else if r < {half} {{
        q
    }} else if q % 2 == 1 {{
        q + 1
    }} else {{
        q
    }}'''
    return fn(f'rne{k}(m: u64) -> u64', clauses, body, requires='m < 16777216')


# ---------------------------------------------------------------- widen

def widen_normal():
    value = f's * {P31} + (e + 112) * {P23} + f * 8192'
    clauses = [('exact', f'result {EQ} {value}'), ('fits', f'result < {P32}')]
    return fn('widen_normal(s: u64, e: u64, f: u64) -> u64', clauses, '    ' + value,
              requires=f's < 2 {AND} 1 {LE} e {AND} e {LE} 30 {AND} f < 1024')


def widen_subnormal():
    clauses, body = [], ''
    for j in range(10):
        lo, hi, scale = 1 << j, 1 << (j + 1), 1 << (23 - j)
        clauses.append((f'top{j}', f'{lo} {LE} f {AND} f < {hi} {IMP} '
                        f'result {EQ} s * {P31} + {103 + j} * {P23} + (f - {lo}) * {scale}'))
        value = f's * {P31} + {(103 + j) * P23} + (f - {lo}) * {scale}'
        if j == 0:
            body += f'    if f < {hi} {{\n        {value}\n    }}'
        elif j < 9:
            body += f' else if f < {hi} {{\n        {value}\n    }}'
        else:
            body += f' else {{\n        {value}\n    }}'
    clauses.append(('fits', f'result < {P32}'))
    return fn('widen_subnormal(s: u64, f: u64) -> u64', clauses, body,
              requires=f's < 2 {AND} 1 {LE} f {AND} f < 1024')


def widen_clauses(H):
    """The contract of widen, stated on the 16-bit pattern H."""
    s, e, f = f'({H} / 32768)', f'(({H} / 1024) % 32)', f'({H} % 1024)'
    out = [('case_zero', f'{e} {EQ} 0 {AND} {f} {EQ} 0 {IMP} result {EQ} {s} * {P31}')]
    for j in range(10):
        lo, hi, scale = 1 << j, 1 << (j + 1), 1 << (23 - j)
        out.append((f'case_sub{j}', f'{e} {EQ} 0 {AND} {lo} {LE} {f} {AND} {f} < {hi} {IMP} '
                    f'result {EQ} {s} * {P31} + {103 + j} * {P23} + ({f} - {lo}) * {scale}'))
    out.append(('case_normal', f'1 {LE} {e} {AND} {e} {LE} 30 {IMP} '
                f'result {EQ} {s} * {P31} + ({e} + 112) * {P23} + {f} * 8192'))
    out.append(('case_inf', f'{e} {EQ} 31 {AND} {f} {EQ} 0 {IMP} result {EQ} {s} * {P31} + 2139095040'))
    out.append(('case_nan', f'{e} {EQ} 31 {AND} 1 {LE} {f} {IMP} '
                f'result {EQ} {s} * {P31} + 2139095040 + 4194304 + ({f} % 512) * 8192'))
    out.append(('fits', f'result < {P32}'))
    return out


def widen16():
    body = f'''    let s = h / 32768;
    let e = (h / 1024) % 32;
    let f = h % 1024;
    if e == 0 {{
        if f == 0 {{
            s * {P31}
        }} else {{
            widen_subnormal(s, f)
        }}
    }} else if e < 31 {{
        widen_normal(s, e, f)
    }} else if f == 0 {{
        s * {P31} + 2139095040
    }} else {{
        s * {P31} + 2139095040 + 4194304 + (f % 512) * 8192
    }}'''
    return fn('widen16(h: u64) -> u64', widen_clauses('h'), body, requires='h < 65536')


def f16_widen():
    return fn('f16_widen(x: u64) -> u64', widen_clauses('(x % 65536)'), '    widen16(x % 65536)', export=True)


# ---------------------------------------------------------------- narrow

def narrow_normal():
    base = '(s * 32768 + (e - 112) * 1024)'
    clauses = [
        ('base', f'{base} {LE} result'),
        ('low', f'(result - {base}) * 8192 {LE} f + 4096'),
        ('high', f'f {LE} (result - {base}) * 8192 + 4096'),
        ('tie', f'f % 8192 {EQ} 4096 {IMP} result % 2 {EQ} 0'),
        ('fits', 'result < 65536'),
    ]
    return fn('narrow_normal(s: u64, e: u64, f: u64) -> u64', clauses,
              '    s * 32768 + (e - 112) * 1024 + rne13(f)',
              requires=f's < 2 {AND} 113 {LE} e {AND} e {LE} 142 {AND} f < {P23}')


def sub_arm_clauses(prefix, s, e, f):
    """low / high / tie for each of the eleven subnormal-result arms (e = 112 .. 102)."""
    out = []
    for ee in range(112, 101, -1):
        d = 1 << (126 - ee)
        half = d >> 1
        m = f'({P23} + {f})'
        out.append((f'{prefix}{ee}_low', f'{e} {EQ} {ee} {IMP} (result - {s} * 32768) * {d} {LE} {m} + {half}'))
        out.append((f'{prefix}{ee}_high', f'{e} {EQ} {ee} {IMP} {m} {LE} (result - {s} * 32768) * {d} + {half}'))
        out.append((f'{prefix}{ee}_tie', f'{e} {EQ} {ee} {AND} {m} % {d} {EQ} {half} {IMP} result % 2 {EQ} 0'))
    return out


def narrow_subnormal():
    clauses = [('base', f's * 32768 {LE} result')] + sub_arm_clauses('e', 's', 'e', 'f') + [('fits', 'result < 65536')]
    body = ''
    for ee in range(112, 101, -1):
        k = 126 - ee
        value = f's * 32768 + rne{k}({P23} + f)'
        if ee == 112:
            body += f'    if e == {ee} {{\n        {value}\n    }}'
        elif ee > 102:
            body += f' else if e == {ee} {{\n        {value}\n    }}'
        else:
            body += f' else {{\n        {value}\n    }}'
    return fn('narrow_subnormal(s: u64, e: u64, f: u64) -> u64', clauses, body,
              requires=f's < 2 {AND} 102 {LE} e {AND} e {LE} 112 {AND} f < {P23}')


def narrow_clauses(B):
    """The contract of narrow, stated on the 32-bit pattern B."""
    s, e, f = f'({B} / {P31})', f'(({B} / {P23}) % 256)', f'({B} % {P23})'
    base = f'({s} * 32768 + ({e} - 112) * 1024)'
    nrm = f'113 {LE} {e} {AND} {e} {LE} 142'
    out = [
        ('case_inf', f'{e} {EQ} 255 {AND} {f} {EQ} 0 {IMP} result {EQ} {s} * 32768 + 31744'),
        ('case_nan', f'{e} {EQ} 255 {AND} 1 {LE} {f} {IMP} result {EQ} {s} * 32768 + 31744 + 512 + ({f} / 8192) % 512'),
        ('case_big', f'143 {LE} {e} {AND} {e} {LE} 254 {IMP} result {EQ} {s} * 32768 + 31744'),
        ('case_small', f'{e} {LE} 101 {IMP} result {EQ} {s} * 32768'),
        ('normal_base', f'{nrm} {IMP} {base} {LE} result'),
        ('normal_low', f'{nrm} {IMP} (result - {base}) * 8192 {LE} {f} + 4096'),
        ('normal_high', f'{nrm} {IMP} {f} {LE} (result - {base}) * 8192 + 4096'),
        ('normal_tie', f'{nrm} {AND} {f} % 8192 {EQ} 4096 {IMP} result % 2 {EQ} 0'),
        ('sub_base', f'102 {LE} {e} {AND} {e} {LE} 112 {IMP} {s} * 32768 {LE} result'),
    ]
    out += sub_arm_clauses('sub', s, e, f)
    out.append(('fits', 'result < 65536'))
    return out


def narrow32():
    body = f'''    let s = b / {P31};
    let e = (b / {P23}) % 256;
    let f = b % {P23};
    if e == 255 {{
        if f == 0 {{
            s * 32768 + 31744
        }} else {{
            s * 32768 + 31744 + 512 + (f / 8192) % 512
        }}
    }} else if e >= 143 {{
        s * 32768 + 31744
    }} else if e >= 113 {{
        narrow_normal(s, e, f)
    }} else if e >= 102 {{
        narrow_subnormal(s, e, f)
    }} else {{
        s * 32768
    }}'''
    return fn('narrow32(b: u64) -> u64', narrow_clauses('b'), body, requires=f'b < {P32}')


def f16_narrow():
    return fn('f16_narrow(x: u64) -> u64', narrow_clauses(f'(x % {P32})'), f'    narrow32(x % {P32})', export=True)


# ---------------------------------------------------------------- round trip

def f16_roundtrip(theorem):
    clauses = []
    if theorem:
        # not a NaN: the pattern comes back unchanged
        clauses.append(('same', f'x % 32768 {LE} 31744 {IMP} result {EQ} x % 65536'))
        # a NaN: sign and low nine payload bits kept, quiet bit forced
        clauses.append(('quiet', f'31744 < x % 32768 {IMP} '
                        f'result {EQ} ((x % 65536) / 32768) * 32768 + 31744 + 512 + ((x % 65536) % 1024) % 512'))
    clauses.append(('fits', 'result < 65536'))
    return fn('f16_roundtrip(x: u64) -> u64', clauses, '    f16_narrow(f16_widen(x))', export=True)


# ---------------------------------------------------------------- self-test
# Every pair below was worked out by hand from the specification (see README.md).

TESTS_WIDEN = [  # binary16 pattern, binary32 pattern, what it is
    ('0000', '00000000', '+0'),
    ('8000', '80000000', '-0'),
    ('0001', '33800000', 'smallest subnormal, 2^-24'),
    ('8001', 'B3800000', 'negative smallest subnormal'),
    ('0002', '34000000', 'subnormal 2^-23'),
    ('0003', '34400000', 'subnormal 3 * 2^-24'),
    ('03FF', '387FC000', 'largest subnormal'),
    ('0400', '38800000', 'smallest normal, 2^-14'),
    ('3555', '3EAAA000', 'nearest half to one third'),
    ('3C00', '3F800000', '1.0'),
    ('C000', 'C0000000', '-2.0'),
    ('7BFF', '477FE000', 'largest finite half, 65504'),
    ('7C00', '7F800000', '+infinity'),
    ('FC00', 'FF800000', '-infinity'),
    ('7E00', '7FC00000', 'quiet NaN'),
    ('7C01', '7FC02000', 'signalling NaN: quiet bit forced, payload kept'),
    ('FE01', 'FFC02000', 'negative quiet NaN with payload'),
    ('13C00', '3F800000', 'argument above 16 bits is reduced'),
]
TESTS_NARROW = [  # binary32 pattern, binary16 pattern, what it is
    ('00000000', '0000', '+0'),
    ('80000000', '8000', '-0'),
    ('00000001', '0000', 'smallest float subnormal: too small'),
    ('80000001', '8000', 'negative, too small'),
    ('32FFFFFF', '0000', 'just below half the smallest subnormal'),
    ('33000000', '0000', 'exactly half the smallest subnormal: tie to even, zero'),
    ('33000001', '0001', 'just above half the smallest subnormal'),
    ('B3000001', '8001', 'the same, negative'),
    ('33800000', '0001', 'smallest subnormal exactly'),
    ('33C00000', '0002', '1.5 * 2^-24: tie, odd quotient rounds up'),
    ('34200000', '0002', '2.5 * 2^-24: tie, even quotient stays'),
    ('387FC000', '03FF', 'largest subnormal exactly'),
    ('387FE000', '0400', 'tie above the largest subnormal: up to the smallest normal'),
    ('38800000', '0400', 'smallest normal'),
    ('3EAAAAAB', '3555', 'one third as a float'),
    ('3F800000', '3C00', '1.0'),
    ('3F800FFF', '3C00', 'just below a tie'),
    ('3F801000', '3C00', 'tie, even quotient: rounds down'),
    ('3F801001', '3C01', 'just above a tie'),
    ('3F803000', '3C02', 'tie, odd quotient: rounds up'),
    ('C0000000', 'C000', '-2.0'),
    ('477FE000', '7BFF', 'largest finite half'),
    ('477FEFFF', '7BFF', 'just below the last tie'),
    ('477FF000', '7C00', '65520: tie rounds up and carries to infinity'),
    ('47800000', '7C00', '65536: too big'),
    ('7F7FFFFF', '7C00', 'largest finite float: too big'),
    ('7F800000', '7C00', '+infinity'),
    ('FF800000', 'FC00', '-infinity'),
    ('7FC00000', '7E00', 'quiet NaN'),
    ('7F800001', '7E00', 'signalling NaN: quiet bit forced, low payload dropped'),
    ('7FA02000', '7F01', 'signalling NaN: top payload bits kept'),
    ('FFC02000', 'FE01', 'negative quiet NaN with payload'),
    ('13F800000', '3C00', 'argument above 32 bits is reduced'),
]
TESTS_ROUNDTRIP = [  # binary16 pattern in, binary16 pattern out
    ('0000', '0000', '+0'),
    ('8000', '8000', '-0'),
    ('0001', '0001', 'smallest subnormal'),
    ('03FF', '03FF', 'largest subnormal'),
    ('0400', '0400', 'smallest normal'),
    ('3C00', '3C00', '1.0'),
    ('7BFF', '7BFF', 'largest finite half'),
    ('FC00', 'FC00', '-infinity'),
    ('7E00', '7E00', 'quiet NaN'),
    ('7C01', '7E01', 'a signalling NaN comes back quiet'),
    ('1ABCD', 'ABCD', 'argument above 16 bits is reduced'),
]
# (call, expected) for the helper-only stages; values typed by hand as well
TESTS_STAGE1 = [
    ('rne13(4096)', '0'), ('rne13(4097)', '1'), ('rne13(12288)', '2'),
    ('widen_normal(0, 15, 0)', '3F800000'), ('widen_normal(0, 30, 1023)', '477FE000'),
    ('widen_normal(1, 16, 0)', 'C0000000'), ('widen_normal(0, 1, 0)', '38800000'),
    ('narrow_normal(0, 127, 0)', '3C00'), ('narrow_normal(0, 127, 4095)', '3C00'),
    ('narrow_normal(0, 127, 4096)', '3C00'), ('narrow_normal(0, 127, 4097)', '3C01'),
    ('narrow_normal(0, 127, 12288)', '3C02'), ('narrow_normal(1, 128, 0)', 'C000'),
    ('narrow_normal(0, 142, 8380416)', '7BFF'), ('narrow_normal(0, 142, 8384512)', '7C00'),
]
TESTS_STAGE2 = [
    ('widen_subnormal(0, 1)', '33800000'), ('widen_subnormal(1, 1)', 'B3800000'),
    ('widen_subnormal(0, 2)', '34000000'), ('widen_subnormal(0, 3)', '34400000'),
    ('widen_subnormal(0, 1023)', '387FC000'),
    ('narrow_subnormal(0, 102, 0)', '0'), ('narrow_subnormal(0, 102, 1)', '1'),
    ('narrow_subnormal(1, 102, 1)', '8001'), ('narrow_subnormal(0, 103, 0)', '1'),
    ('narrow_subnormal(0, 103, 4194304)', '2'), ('narrow_subnormal(0, 104, 2097152)', '2'),
    ('narrow_subnormal(0, 112, 8372224)', '3FF'), ('narrow_subnormal(0, 112, 8380416)', '400'),
]


def test_fn(name, rows):
    text = f'fn {name}() -> u8 {{\n    if '
    text += '\n        && '.join(rows)
    text += '\n    { 0 } else { 1 }\n}\n'
    return text


def self_test(stage):
    out = []
    if stage <= 2:
        rows = [f'{call} == {int(want, 16)}' for call, want in TESTS_STAGE1 + (TESTS_STAGE2 if stage == 2 else [])]
        out.append(test_fn('test_helpers', rows))
        out.append('pub fn main() -> u8 {\n    if test_helpers() == 0 { 0 } else { 1 }\n}\n')
        return out
    for name, call, tests in (('test_widen', 'f16_widen', TESTS_WIDEN), ('test_narrow', 'f16_narrow', TESTS_NARROW),
                              ('test_roundtrip', 'f16_roundtrip', TESTS_ROUNDTRIP)):
        notes = ''.join(f'// {call}(0x{a}) == 0x{w}   {note}\n' for a, w, note in tests)
        rows = [f'{call}({int(a, 16)}) == {int(w, 16)}' for a, w, _ in tests]
        out.append(notes + test_fn(name, rows))
    out.append('// Self-test: returns 0 only if every pair above is right.\n'
               'pub fn main() -> u8 {\n    if test_widen() == 0 && test_narrow() == 0 && test_roundtrip() == 0 { 0 } else { 1 }\n}\n')
    return out


HEADER = '''#![dialect(Rattle)]

// f16conv: IEEE 754 binary16 <-> binary32 conversion on unsigned bit patterns.
// GENERATED by gen_f16.py (stage STAGE) - edit the generator, not this file.
//
// What the functions compute (round to nearest, ties to even; no flags, no exceptions):
//   f16_widen(x)      the binary32 pattern of the binary16 pattern x % 65536
//   f16_narrow(x)     the binary16 pattern nearest to the binary32 pattern x % 4294967296
//   f16_roundtrip(x)  f16_narrow(f16_widen(x))
// Fields: a binary16 pattern h has s = h / 32768, e = (h / 1024) % 32, f = h % 1024;
//         a binary32 pattern b has s = b / 2147483648, e = (b / 8388608) % 256, f = b % 8388608.
// Bodies use only + - * and / % by literal powers of two (no bit operators, no loops).
// Clauses are over the natural numbers: nothing wraps, and every subtraction in a clause
// is guarded by a premise that makes it exact.
'''


def source(stage):
    parts = [HEADER.replace('STAGE', str(stage))]
    parts.append('// ---- rounding: nearest multiple of a literal power of two, ties to even ----\n')
    parts.append(rne(13))
    if stage >= 2:
        parts += [rne(k) for k in range(14, 25)]
    parts.append('// ---- binary16 -> binary32 ----\n')
    parts.append(widen_normal())
    if stage >= 2:
        parts.append(widen_subnormal())
    if stage >= 3:
        parts += [widen16(), f16_widen()]
    parts.append('// ---- binary32 -> binary16 ----\n')
    parts.append(narrow_normal())
    if stage >= 2:
        parts.append(narrow_subnormal())
    if stage >= 3:
        parts += [narrow32(), f16_narrow()]
        parts.append('// ---- there and back ----\n')
        parts.append(f16_roundtrip(theorem=stage >= 4))
    parts.append('// ---- self-test ----\n')
    parts += self_test(stage)
    return '\n'.join(parts)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', type=int, default=4, choices=(1, 2, 3, 4))
    ap.add_argument('--out', default='f16conv.rt')
    a = ap.parse_args()
    text = source(a.stage)
    with open(a.out, 'w', encoding='utf-8') as fh:
        fh.write(text)
    print(f'wrote {a.out}: stage {a.stage}, {len(text.encode("utf-8"))} bytes, {text.count(chr(10))} lines')
