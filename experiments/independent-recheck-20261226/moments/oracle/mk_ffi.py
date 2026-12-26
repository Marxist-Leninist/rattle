#!/usr/bin/env python3
"""Derived FFI variant: the published native-qualification/moments.rt kept byte-for-byte, followed by 14 C-ABI
wrappers fm_<name> that carry the same requires/ensures text and only call the published function."""
import hashlib, re, json
from pathlib import Path
W = Path('<work>/moments')
src = (W / 'c_493211f9/native-qualification/moments.rt').read_text()
assert hashlib.sha256(src.encode()).hexdigest() == '078795f519d1938817ce8746173eb49465ce3b3617f784e1fc883322e782d040'
lines = src.split('\n')
fns = []; i = 0
while i < len(lines):
    m = re.match(r'pub fn (\w+)\((.*)\) -> u64$', lines[i])
    if m:
        name, params = m.group(1), m.group(2)
        j = i + 1; contract = []
        while not lines[j].startswith('{'):
            contract.append(lines[j]); j += 1
        args = ', '.join(p.split(':')[0].strip() for p in params.split(','))
        assert all(p.split(':')[1].strip() == 'u64' for p in params.split(','))
        fns.append((name, params, contract, args)); i = j
    i += 1
assert len(fns) == 14, len(fns)
out = [src.rstrip('\n'), '', '// ---- appended by the independent recheck (not part of the published file): C-ABI wrappers ----']
for name, params, contract, args in fns:
    out += ['', '#[total]', '#[unsafe(no_mangle)]', f'pub extern "C" fn fm_{name}({params}) -> u64', *contract, '{ ' + f'{name}({args})' + ' }']
t = '\n'.join(out) + '\n'
assert t.startswith(src.rstrip('\n'))
p = W / 'ffi' / 'moments_ffi.rt'
if not p.exists(): p.write_text(t)
assert p.read_text() == t
(W / 'ffi_functions.json').write_text(json.dumps([{'name': n, 'params': ps, 'contract': [c.strip() for c in ct]} for n, ps, ct, a in fns], indent=1, ensure_ascii=False) + '\n')
print(len(fns), 'wrappers;', len(t.encode()), 'bytes; sha256', hashlib.sha256(t.encode()).hexdigest())
