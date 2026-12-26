#!/usr/bin/env python3
"""Derived FFI variant G: the published native-qualification/moments.rt kept byte-for-byte, followed by 14 total
C-ABI wrappers fm_<name> with NO requires: each tests the published precondition at run time, calls the published
function inside it, and returns u64::MAX outside it. Contract of each wrapper: PRECONDITION -> (published ensures)."""
import hashlib, re, json
from pathlib import Path
W = Path('<work>/moments')
src = (W / 'c_493211f9/native-qualification/moments.rt').read_text()
assert hashlib.sha256(src.encode()).hexdigest() == '078795f519d1938817ce8746173eb49465ce3b3617f784e1fc883322e782d040'
GUARD = {
 'append_count': 'n <= 63',
 'append_sum': 's <= 32256 && x <= 512',
 'append_square_sum': 'q <= 16515072 && x <= 512',
 'append_product_sum': 'p <= 16515072 && x <= 512 && y <= 512',
 'merge_count': 'a <= 64 && b <= 64 && a + b <= 64',
 'merge_sum': 'a <= 32768 && b <= 32768 && a + b <= 32768',
 'merge_square_sum': 'a <= 16777216 && b <= 16777216 && a + b <= 16777216',
 'scatter_nonnegative': 'n <= 64 && s <= 32768 && q <= 16777216',
 'scatter_numerator': 'n <= 64 && s <= 32768 && q <= 16777216 && s * s <= n * q',
 'population_denominator': '1 <= n && n <= 64',
 'sample_denominator': '2 <= n && n <= 64',
 'covariance_magnitude': 'n <= 64 && sx <= 32768 && sy <= 32768 && prod <= 16777216',
 'covariance_sign': 'n <= 64 && sx <= 32768 && sy <= 32768 && prod <= 16777216',
 'gram_psd_gate': 'dx <= 1073741824 && dy <= 1073741824 && c <= 1073741824',
}
lines = src.split('\n'); fns = []; i = 0
while i < len(lines):
    m = re.match(r'pub fn (\w+)\((.*)\) -> u64$', lines[i])
    if m:
        name, params = m.group(1), m.group(2); j = i + 1; contract = []
        while not lines[j].startswith('{'):
            contract.append(lines[j].strip()); j += 1
        text = ' '.join(contract)
        mm = re.match(r'requires \{ (.*?) \} ensures \{ (.*) \}$', text); assert mm, text
        args = ', '.join(p.split(':')[0].strip() for p in params.split(','))
        fns.append((name, params, mm.group(1), mm.group(2).strip(), args)); i = j
    i += 1
assert len(fns) == 14 and {f[0] for f in fns} == set(GUARD)
out = [src.rstrip('\n'), '', '// ---- appended by the independent recheck (not part of the published file): guarded total C-ABI wrappers ----']
for name, params, req, ens, args in fns:
    out += ['', '#[total]', '#[unsafe(no_mangle)]', f'pub extern "C" fn fm_{name}({params}) -> u64',
            '    ensures { ' + req + ' → (' + ens + ') }',
            '{ if ' + GUARD[name] + ' { ' + f'{name}({args})' + ' } else { 18446744073709551615 } }']
t = '\n'.join(out) + '\n'; assert t.startswith(src.rstrip('\n'))
p = W / 'ffig' / 'moments_ffig.rt'
if not p.exists(): p.write_text(t)
assert p.read_text() == t
print(len(fns), 'wrappers;', len(t.encode()), 'bytes; sha256', hashlib.sha256(t.encode()).hexdigest())
