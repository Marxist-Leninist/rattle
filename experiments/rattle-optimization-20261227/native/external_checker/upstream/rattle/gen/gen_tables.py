#!/usr/bin/env python3
"""gen_tables.py -- writes cubincheck.rt from the hand-written template cubincheck.rt.in and the tables of
tcb/spec/SPEC.md (only SPEC.md is read; nothing of the oracle).

Generated from SPEC.md:
  * form_of(lo, hi)  -- section 10.1/10.2/10.3: the whitelist row (form id 0..117) whose signature equals the
                        word's signature, or 118. For each op12 the fixed (non-FREE) bits in [12, 104) are
                        merged into runs and compared run by run with the row's fixed bits, using only division
                        and remainder by literal powers of two.
  * GPR_W            -- section 10.4: per form id f, the widths of the GPR fields Rd, Ra, Rb, Rc at index
                        4*f + slot (0 = the layout has no such field). Derived from the 10.4 rules and the
                        form's fixed bits, then checked against table 10.3's "register widths" column.
  * has_cbank(op)    -- op12 values whose layout has a cbank operand (Coff, Cbank).
  * lit_*/pre_*      -- byte-exact matchers of the exact role names and role prefixes of section 5.

usage: python3 -I gen_tables.py SPEC.md cubincheck.rt.in cubincheck.rt
The script also self-tests its own translation (every row decodes to itself, random FREE values keep the
row, random fixed-bit flips leave it) against a direct implementation of the signature definition.
"""
import hashlib
import random
import re
import sys

spec_path, tmpl_path, out_path = sys.argv[1:4]
spec_bytes = open(spec_path, 'rb').read()
spec = spec_bytes.decode('utf-8')


def part(text, start, end):
    a = text.index(start)
    b = text.index(end, a)
    return text[a:b]


# ---------------------------------------------------------------- 10.2 layouts
s102 = part(spec, '### 10.2', '### 10.3')
layouts = {}
order = []
for line in s102.splitlines():
    m = re.match(r'^\| (0x[0-9a-f]+) \| (.+?) \| (.+?) \|\s*$', line)
    if not m:
        continue
    op = int(m.group(1), 16)
    fields = [(n, k.strip(), int(p), int(w))
              for n, k, p, w in re.findall(r'([A-Za-z0-9]+) ([^\[\]]*?) \[(\d+),(\d+)\]', m.group(2))]
    fr = m.group(3).strip()
    free = [] if fr == '(none)' else [x.strip() for x in fr.split(',')]
    names = [f[0] for f in fields]
    assert fields and all(x in names for x in free), (hex(op), free, names)
    assert op not in layouts and op < 4096
    layouts[op] = (fields, free)
    order.append(op)
assert len(layouts) == 69, len(layouts)

# GPR field positions are the same in every layout (section 10.2)
GPR_POS = {'Rd': 16, 'Ra': 24, 'Rb': 32, 'Rc': 64}
for op, (fields, free) in layouts.items():
    for n, k, p, w in fields:
        if k == 'GPR':
            assert n in GPR_POS and GPR_POS[n] == p and w == 8, (hex(op), n, p, w)
        if n == 'G':
            assert (k, p, w) == ('guard', 12, 4), hex(op)
        if n == 'Coff':
            assert (p, w) == (40, 14), hex(op)
        if n == 'Cbank':
            assert (p, w) == (54, 5), hex(op)
        if n == 'T':
            assert (p, w) == (34, 48), hex(op)
        if n == 'Bar':
            assert (p, w) == (54, 4), hex(op)
        if n == 'Moff':
            assert (p, w) == (40, 24), hex(op)
    assert any(n == 'G' for n, _, _, _ in fields), hex(op)

# ---------------------------------------------------------------- 10.3 whitelist
s103 = part(spec, '### 10.3', '### 10.4')
forms = []
for line in s103.splitlines():
    m = re.match(r'^\| (\d+) \| (0x[0-9a-f]+) \| (0x[0-9a-f]+) \| (0x[0-9a-f]+) \| `([^`]+)` \| ([^|]+) \|', line)
    if not m:
        continue
    forms.append((int(m.group(1)), int(m.group(2), 16), int(m.group(3), 16), int(m.group(4), 16),
                  m.group(5), m.group(6).strip()))
assert [f[0] for f in forms] == list(range(118)), len(forms)
NF = len(forms)


def freemask(op):
    fields, free = layouts[op]
    m = 0
    for n, k, p, w in fields:
        if n in free:
            m |= ((1 << w) - 1) << p
    return m


for fid, op, flo, fhi, nm, wcol in forms:
    assert op in layouts, (fid, hex(op))
    assert flo & 0xfff == op, fid
    assert fhi < (1 << 40), fid
    fm = freemask(op)
    w = flo | (fhi << 64)
    assert w & fm == 0, ('row has FREE bits set', fid)

# signatures are unique
sigs = {}
for fid, op, flo, fhi, nm, wcol in forms:
    key = (op, flo, fhi)
    assert key not in sigs, (fid, sigs.get(key))
    sigs[key] = fid


def sig(lo, hi):
    op = lo & 0xfff
    if op not in layouts:
        return None
    fm = freemask(op)
    w = (lo | ((hi % (1 << 40)) << 64)) & ~fm & ((1 << 104) - 1)
    return (op, w & ((1 << 64) - 1), w >> 64)


def ref_form(lo, hi):
    s = sig(lo, hi)
    if s is None:
        return NF
    return sigs.get(s, NF)


def runs_of(op):
    fm = freemask(op)
    runs = []
    for b in range(12, 104):
        if (fm >> b) & 1:
            continue
        if runs and runs[-1][1] == b and b != 64:
            runs[-1][1] = b + 1
        else:
            runs.append([b, b + 1])
    return [tuple(r) for r in runs]


def P(k):
    return str(1 << k)


def run_expr(a, b):
    if b <= 64:
        n = b - a
        if b == 64:
            return 'lo / ' + P(a)
        return '(lo / ' + P(a) + ') % ' + P(n)
    a2, b2 = a - 64, b - 64
    n = b2 - a2
    if a2 == 0 and b2 == 40:
        return 'h'
    if a2 == 0:
        return 'h % ' + P(n)
    if b2 == 40:
        return 'h / ' + P(a2)
    return '(h / ' + P(a2) + ') % ' + P(n)


def run_val(a, b, lo, hi):
    w = lo | ((hi % (1 << 40)) << 64)
    return (w >> a) & ((1 << (b - a)) - 1)


def gen_form(lo, hi):
    """Python mirror of the generated Rattle form_of."""
    op = lo % 4096
    if op not in layouts:
        return NF
    rs = runs_of(op)
    for fid, fop, flo, fhi, nm, wcol in forms:
        if fop != op:
            continue
        if all(run_val(a, b, lo, hi) == run_val(a, b, flo, fhi) for a, b in rs):
            return fid
    return NF


rng = random.Random(20261227)
for fid, op, flo, fhi, nm, wcol in forms:
    assert gen_form(flo, fhi) == fid == ref_form(flo, fhi)
    fm = freemask(op)
    for _ in range(200):
        r = rng.getrandbits(128) & fm
        lo2 = flo | (r & ((1 << 64) - 1))
        hi2 = fhi | (r >> 64) | (rng.getrandbits(24) << 40)  # bits [104,128) are outside the signature
        assert gen_form(lo2, hi2) == fid == ref_form(lo2, hi2), fid
    for _ in range(200):
        b = rng.randrange(0, 104)
        w = (flo | (fhi << 64)) ^ (1 << b)
        lo2, hi2 = w & ((1 << 64) - 1), w >> 64
        assert gen_form(lo2, hi2) == ref_form(lo2, hi2), (fid, b)
for _ in range(20000):
    lo2, hi2 = rng.getrandbits(64), rng.getrandbits(64)
    assert gen_form(lo2, hi2) == ref_form(lo2, hi2)

# ---------------------------------------------------------------- 10.4 widths
SZW = {4: 1, 5: 2, 6: 4}


def widths(op, flo, fhi):
    fields, free = layouts[op]
    names = [f[0] for f in fields]
    W = {s: (1 if s in names else 0) for s in ('Rd', 'Ra', 'Rb', 'Rc')}
    size = (fhi >> 9) & 7     # bits(73, 3)
    dot_e = (fhi >> 8) & 1    # bits(72, 1)
    if op == 0x381:
        W['Rd'] = SZW[size]
        W['Ra'] = 2 if dot_e else 1
    if op == 0x386:
        W['Rb'] = SZW[size]
        W['Ra'] = 2 if dot_e else 1
    if op == 0x388:
        W['Rb'] = SZW[size]
    if op == 0x984:
        W['Rd'] = SZW[size]
    if op == 0x625:
        W['Rd'] = 2
    if op == 0x825:
        W['Rd'] = 2
        W['Rc'] = 2
    if op == 0x805:
        W['Rd'] = 2
    if op == 0x950:
        W['Ra'] = 2
    return W


gpr_w = []
for fid, op, flo, fhi, nm, wcol in forms:
    W = widths(op, flo, fhi)
    want = {}
    if wcol != '-':
        for item in wcol.split(','):
            k, v = item.strip().split('=')
            want[k] = int(v)
    got = {k: v for k, v in W.items() if v not in (0, 1)}
    assert got == want, (fid, nm, got, want)
    # the size-code and .E bits that 10.4 reads must be fixed (part of the signature)
    if op in (0x381, 0x386, 0x388, 0x984):
        assert (freemask(op) >> 72) & 0xf == 0, fid
    gpr_w += [W['Rd'], W['Ra'], W['Rb'], W['Rc']]
assert len(gpr_w) == 4 * NF

cbank_ops = sorted(op for op, (fields, free) in layouts.items() if any(n == 'Coff' for n, _, _, _ in fields))
assert all(any(n == 'Cbank' for n, _, _, _ in layouts[op][0]) for op in cbank_ops)

# ---------------------------------------------------------------- section 5 role names
s5 = part(spec, '**Roles.**', '**Table 5.1')
EXACT = [('lit_shstrtab', '.shstrtab'), ('lit_strtab', '.strtab'), ('lit_symtab', '.symtab'),
         ('lit_debug_frame', '.debug_frame'), ('lit_rel_debug_frame', '.rel.debug_frame'),
         ('lit_nv_info', '.nv.info'), ('lit_nv_callgraph', '.nv.callgraph'),
         ('lit_nv_rel_action', '.nv.rel.action'), ('lit_nv_constant3', '.nv.constant3'),
         ('lit_note_nv_tkinfo', '.note.nv.tkinfo'), ('lit_note_nv_cuinfo', '.note.nv.cuinfo')]
PREFIX = [('pre_text', '.text.'), ('pre_nv_info', '.nv.info.'), ('pre_nv_constant0', '.nv.constant0.'),
          ('pre_nv_constant2', '.nv.constant2.'), ('pre_nv_shared', '.nv.shared.')]
exact_txt = re.search(r'exact names `([^`]+)`', s5.replace('\n', ' ')).group(1).split()
assert exact_txt == [s for _, s in EXACT], exact_txt
pre_txt = re.search(r'P ∈ \{([^}]+)\}', s5).group(1).replace(' ', '').split(',')
assert pre_txt == [s for _, s in PREFIX], pre_txt

# ---------------------------------------------------------------- emit
out = []
emit = out.append
digest = hashlib.sha256(spec_bytes).hexdigest()
emit('// ===================================================================================== generated')
emit('// Generated by gen/gen_tables.py from tcb/spec/SPEC.md (sha256 %s)' % digest)
emit('// sections 5 (role names), 10.2 (layouts, FREE fields), 10.3 (118 forms) and 10.4 (register widths).')
emit('// Do not edit by hand: change the generator or SPEC.md and regenerate.')
emit('')
emit('// GPR_W[4 * f + s]: width of GPR field s (0 Rd, 1 Ra, 2 Rb, 3 Rc) of form f; 0 = the layout has no such field.')
rows = []
for i in range(0, len(gpr_w), 16):
    rows.append('    ' + ', '.join(str(x) for x in gpr_w[i:i + 16]) + ',')
emit('const GPR_W: [u64; %d] = [' % len(gpr_w))
out.extend(rows)
emit('];')
emit('')
emit('// width of GPR field s of form f (SPEC 10.4); 0 if the form has no such field or f is not a form id')
emit('#[total]')
emit('fn gpr_w(f: u64, s: u64) -> u64')
emit('    ensures le { result ≤ 4 }')
emit('{')
emit('    if f >= %d {' % NF)
emit('        return 0;')
emit('    }')
emit('    if s >= 4 {')
emit('        return 0;')
emit('    }')
emit('    let ix: usize = (f * 4 + s) as usize;')
emit('    clampv(GPR_W[ix], 4)')
emit('}')
emit('')
emit('// 1 if the layout of op12 has a cbank operand (Coff [40,14], Cbank [54,5]); SPEC 10.2')
emit('#[total]')
emit('fn has_cbank(op: u64) -> u64')
emit('    ensures bit { result ≤ 1 }')
emit('{')
for op in cbank_ops:
    emit('    if op == %d {' % op)
    emit('        return 1;')
    emit('    }')
emit('    0')
emit('}')
emit('')
emit('// SPEC 10.1: the form id (0..%d) whose signature equals that of the word lo + 2^64 hi, or %d if the word' % (NF - 1, NF))
emit('// does not decode. The signature ignores the FREE fields of the op12 layout and the bits [104, 128).')
emit('#[total]')
emit('fn form_of(lo: u64, hi: u64) -> u64')
emit('    ensures range { result ≤ %d }' % NF)
emit('{')
emit('    let op: u64 = lo % 4096;')
emit('    let h: u64 = hi % 1099511627776;')
for op in order:
    rs = runs_of(op)
    fr = [f for f in forms if f[1] == op]
    emit('    if op == %d {' % op)
    emit('        // op12 0x%03x; fixed bits %s' % (op, ' '.join('[%d,%d)' % r for r in rs)))
    for j, (a, b) in enumerate(rs):
        emit('        let x%d: u64 = %s;' % (j, run_expr(a, b)))
    for fid, fop, flo, fhi, nm, wcol in fr:
        conds = ' && '.join('x%d == %d' % (j, run_val(a, b, flo, fhi)) for j, (a, b) in enumerate(rs))
        emit('        if %s {' % conds)
        emit('            return %d; // %s' % (fid, nm))
        emit('        }')
    emit('        return %d;' % NF)
    emit('    }')
emit('    %d' % NF)
emit('}')
emit('')


def matcher(name, text, terminated):
    emit('// 1 if the bytes at o are "%s"%s' % (text, ' followed by a 0 byte' if terminated else ''))
    emit('#[total]')
    emit('fn %s(buf: &[u8; 65536], o: u64) -> u64' % name)
    emit('    ensures bit { result ≤ 1 }')
    emit('{')
    emit('    if o > 131072 {')
    emit('        return 0;')
    emit('    }')
    bs = list(text.encode('ascii')) + ([0] if terminated else [])
    for k, c in enumerate(bs):
        at = 'o' if k == 0 else 'o + %d' % k
        emit('    if rd8(buf, %s) != %d {' % (at, c))
        emit('        return 0;')
        emit('    }')
    emit('    1')
    emit('}')
    emit('')


for name, text in EXACT:
    matcher(name, text, True)
for name, text in PREFIX:
    matcher(name, text, False)

gen = '\n'.join(out) + '\n'

# the form names of table 10.3 for the C driver (opcode_histogram keys)
hdr = ['/* generated by gen/gen_tables.py from SPEC.md table 10.3 (sha256 %s): form id -> name */' % digest,
       'static const char *const FORM_NAME[%d] = {' % NF]
for fid, op, flo, fhi, nm, wcol in forms:
    assert all(0x20 <= ord(c) < 0x7f and c not in '"\\' for c in nm), nm
    hdr.append('    "%s",' % nm)
hdr.append('};')
open(out_path.rsplit('/', 1)[0] + '/forms_names.h' if '/' in out_path else 'forms_names.h', 'w', encoding='utf-8').write('\n'.join(hdr) + '\n')
tmpl = open(tmpl_path, encoding='utf-8').read()
marker = '// @@GENERATED@@\n'
assert tmpl.count(marker) == 1
text = tmpl.replace(marker, gen)
open(out_path, 'w', encoding='utf-8').write(text)
print('forms', NF, 'layouts', len(layouts), 'cbank ops', [hex(x) for x in cbank_ops])
print('wrote', out_path, len(text.splitlines()), 'lines; spec sha256', digest)
