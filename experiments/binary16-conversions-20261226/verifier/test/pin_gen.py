"""pin_gen.py - verifier's own clause reader.
Reads the ensures clauses of the three exports from the REBUILT f16conv.so.axioms, checks that they are
character for character the clauses of the source, parses each with the operator levels that the prover's
library declares (lib/src/Nat.antt: infixl 65 + -, infixl 70 * / %, infix 50 <= <; infix 4 ==; x infixr 2;
-> loosest), checks that 64-bit arithmetic cannot wrap, classifies the shape of each conclusion and writes
C code (clauses.inc) plus a JSON description. Natural-number meaning: a - b is 0 where a < b.
usage: pin_gen.py AXIOMS SOURCE OUT.inc OUT.json"""
import re, sys, json
AX, SRC, OUT, OUTJ = sys.argv[1:5]
EXPORTS = ['f16_widen', 'f16_narrow', 'f16_roundtrip']
CL = re.compile(r'^\s*ensures (\w+) \{ (.*) \}\s*$')

def from_axioms(text):
    got, cur = {}, None
    for line in text.split('\n'):
        m = re.match(r'^export f16conv::(\w+), as symbol `(\w+)`$', line)
        if m: cur = m.group(1); assert m.group(1) == m.group(2); got[cur] = []; continue
        m = CL.match(line)
        if m and cur: got[cur].append((m.group(1), m.group(2)))
    return got

def from_source(text):
    got, lines = {}, text.split('\n')
    for name in EXPORTS:
        i = lines.index(f'pub extern "C" fn {name}(x: u64) -> u64'); got[name] = []; i += 1
        while lines[i] != '{':
            m = CL.match(lines[i]); assert m, lines[i]; got[name].append((m.group(1), m.group(2))); i += 1
    return got

LEVEL = {'\u2192': (0, 'r'), '\u228e': (1, 'r'), '\u00d7': (2, 'r'), '\u2261': (4, 'n'), '\u2264': (50, 'n'), '<': (50, 'n'),
         '+': (65, 'l'), '-': (65, 'l'), '*': (70, 'l'), '/': (70, 'l'), '%': (70, 'l')}
ARITH, CMP, LOGIC = '+-*/%', '\u2261\u2264<', '\u2192\u00d7'

def tokens(s):
    out, i = [], 0
    while i < len(s):
        c = s[i]
        if c == ' ': i += 1; continue
        m = re.match(r'\d+', s[i:])
        if m: out.append(('num', int(m.group()))); i += len(m.group()); continue
        m = re.match(r'[A-Za-z_]\w*', s[i:])
        if m: out.append(('var', m.group())); i += len(m.group()); continue
        assert c in LEVEL or c in '()', 'unknown character %r in %r' % (c, s)
        out.append(('op', c)); i += 1
    return out

class Parser:
    def __init__(self, s): self.t, self.i = tokens(s), 0
    def peek(self): return self.t[self.i] if self.i < len(self.t) else ('end', None)
    def atom(self):
        k, v = self.peek(); self.i += 1
        if k == 'num': return ('num', v)
        if k == 'var': assert v in ('x', 'result'), v; return ('var', v)
        assert (k, v) == ('op', '('), (k, v)
        e = self.expr(0); assert self.peek() == ('op', ')'); self.i += 1; return e
    def expr(self, minlev):
        left = self.atom()
        while True:
            k, v = self.peek()
            if k != 'op' or v not in LEVEL or LEVEL[v][0] < minlev: return left
            lev, assoc = LEVEL[v]; self.i += 1
            right = self.expr(lev if assoc == 'r' else lev + 1)
            left = (v, left, right)
            if assoc == 'n':
                k2, v2 = self.peek(); assert not (k2 == 'op' and v2 in LEVEL and LEVEL[v2][0] == lev), 'chained non-associative operator'
def parse(s):
    p = Parser(s); e = p.expr(0); assert p.peek()[0] == 'end', s; return e

def kind(n):
    if n[0] in ('num', 'var'): return 'nat'
    a, b = kind(n[1]), kind(n[2])
    if n[0] in ARITH: assert a == b == 'nat'; return 'nat'
    if n[0] in CMP: assert a == b == 'nat'; return 'prop'
    assert n[0] in LOGIC and a == b == 'prop', n[0]; return 'prop'

XMAX, RMAX = 2**64 - 1, 2**33
def ub(n):
    if n[0] == 'num': return n[1]
    if n[0] == 'var': return XMAX if n[1] == 'x' else RMAX
    a = ub(n[1])
    if n[0] in '/%': assert n[2][0] == 'num' and n[2][1] > 0, 'divisor must be a positive literal'
    b = ub(n[2])
    r = {'+': a + b, '*': a * b, '-': a, '/': a // max(b, 1), '%': min(a, b - 1)}[n[0]]
    assert r < 2**64, 'could wrap in 64 bits'
    return r
def check_bounds(n):
    if n[0] in ('num', 'var'): return
    check_bounds(n[1]); check_bounds(n[2])
    if n[0] in ARITH: ub(n)

def c_nat(n):
    if n[0] == 'num': return '%dull' % n[1]
    if n[0] == 'var': return n[1]
    a, b = c_nat(n[1]), c_nat(n[2])
    return 'monus(%s, %s)' % (a, b) if n[0] == '-' else '(%s %s %s)' % (a, n[0], b)
def c_prop(n):
    if n[0] == '\u00d7': return '(%s && %s)' % (c_prop(n[1]), c_prop(n[2]))
    if n[0] == '\u2192': return '(!%s || %s)' % (c_prop(n[1]), c_prop(n[2]))
    return '(%s %s %s)' % (c_nat(n[1]), {'\u2261': '==', '\u2264': '<=', '<': '<'}[n[0]], c_nat(n[2]))

def py_nat(n, x, result):
    if n[0] == 'num': return n[1]
    if n[0] == 'var': return x if n[1] == 'x' else result
    a, b = py_nat(n[1], x, result), py_nat(n[2], x, result)
    return {'+': lambda: a + b, '*': lambda: a * b, '-': lambda: max(a - b, 0), '/': lambda: a // b, '%': lambda: a % b}[n[0]]()
def py_prop(n, x, result):
    if n[0] == '\u00d7': return py_prop(n[1], x, result) and py_prop(n[2], x, result)
    if n[0] == '\u2192': return (not py_prop(n[1], x, result)) or py_prop(n[2], x, result)
    a, b = py_nat(n[1], x, result), py_nat(n[2], x, result)
    return {'\u2261': a == b, '\u2264': a <= b, '<': a < b}[n[0]]

RES = ('var', 'result')
def has_result(n): return n == RES or (n[0] not in ('num', 'var') and (has_result(n[1]) or has_result(n[2])))
def scaled_diff(n): return n[0] == '*' and n[2][0] == 'num' and n[1][0] == '-' and n[1][1] == RES and not has_result(n[1][2])
def shape(c):
    op = c[0]
    if op == '\u2261' and c[1] == RES and not has_result(c[2]): return 'exact'                 # result = E
    if op == '\u2261' and c[1] == ('%', RES, ('num', 2)) and c[2] == ('num', 0): return 'even'   # result % 2 = 0
    if op == '\u2264' and c[2] == RES and not has_result(c[1]): return 'lower'                 # E <= result
    if op == '<' and c[1] == RES and not has_result(c[2]): return 'upper'                      # result < E
    if op == '\u2264' and scaled_diff(c[1]) and not has_result(c[2]): return 'down_set'        # (result - E1) * K <= E2
    if op == '\u2264' and not has_result(c[1]) and c[2][0] == '+' and scaled_diff(c[2][1]) and c[2][2][0] == 'num': return 'up_set'   # E2 <= (result - E1) * K + K2
    return 'other'

ax = from_axioms(open(AX, encoding='utf-8').read()); src = from_source(open(SRC, encoding='utf-8').read())
assert list(ax) == EXPORTS, list(ax)
desc, c = {'axioms_equal_source_clauses': ax == src, 'exports': {}}, []
assert ax == src, 'axioms file and source disagree on the clauses of an export'
parsed = {}
for name in EXPORTS:
    short = name[4:]; rows = []; parsed[name] = []
    for cname, text in ax[name]:
        tree = parse(text); assert kind(tree) == 'prop'; check_bounds(tree)
        prem, concl = (tree[1], tree[2]) if tree[0] == '\u2192' else (None, tree)
        assert concl[0] != '\u2192' and (prem is None or not has_result(prem)), 'premise must not mention result'
        rows.append({'name': cname, 'has_premise': prem is not None, 'shape': shape(concl), 'text': text})
        parsed[name].append((cname, prem, concl))
    desc['exports'][name] = rows
    n = len(rows)
    c.append('#define NCL_%s %d' % (short, n))
    c.append('static const char *NAME_%s[] = {%s};' % (short, ', '.join('"%s"' % r['name'] for r in rows)))
    c.append('static const char *SHAPE_%s[] = {%s};' % (short, ', '.join('"%s"' % r['shape'] for r in rows)))
    c.append('static const int HASPREM_%s[] = {%s};' % (short, ', '.join(str(int(r['has_premise'])) for r in rows)))
    P = [c_prop(p) if p is not None else '1' for _, p, _ in parsed[name]]
    C = [c_prop(q) for _, _, q in parsed[name]]
    c.append('static inline void PREM_%s(u64 x, unsigned char *p) {\n%s\n}' % (short, '\n'.join('    p[%d] = %s;' % (i, P[i]) for i in range(n))))
    c.append('static inline int ALL_%s(u64 x, u64 result, const unsigned char *p) {\n    (void)x;\n    return %s;\n}' % (short, '\n        && '.join('(!p[%d] || %s)' % (i, C[i]) for i in range(n))))
    c.append('static inline int FIRSTBAD_%s(u64 x, u64 result, const unsigned char *p) {\n    (void)x;\n%s\n    return -1;\n}' % (short, '\n'.join('    if (p[%d] && !%s) return %d;' % (i, C[i], i) for i in range(n))))
    c.append('static inline int NEXACT_%s(const unsigned char *p) { return %s; }' % (short, ' + '.join('p[%d]' % i for i in range(n) if rows[i]['shape'] == 'exact') or '0'))
    c.append('static inline ull MASK_%s(u64 x) {\n    return %s;\n}' % (short, '\n         | '.join('((ull)%s << %d)' % (P[i], i) for i in range(n))))
    c.append('static inline int CONC_%s(int i, u64 x, u64 result) {\n    (void)x;\n    switch (i) {\n%s\n    }\n    return 1;\n}' % (short, '\n'.join('    case %d: return %s;' % (i, C[i]) for i in range(n))))
    c.append('#define EVENMASK_%s %dull' % (short, sum(1 << i for i in range(n) if rows[i]['shape'] == 'even')))
    c.append('#define EXACTMASK_%s %dull' % (short, sum(1 << i for i in range(n) if rows[i]['shape'] == 'exact')))
open(OUT, 'w').write('/* generated by pin_gen.py from the rebuilt f16conv.so.axioms */\n' + '\n'.join(c) + '\n')
json.dump(desc, open(OUTJ, 'w'), indent=1, ensure_ascii=False)

# self-check of the reader on hand-derived pairs (typed by hand in pairs.py): expected passes, neighbours fail
import importlib.util, ctypes, types
def holds(name, x, r): return all((p is None or py_prop(p, x, 0)) is False or py_prop(q, x, r) for _, p, q in parsed[name])
HAND = {'f16_widen': [(0x0005, 0x34A00000), (0x83FF, 0xB87FC000), (0x3E00, 0x3FC00000), (0xFF55, 0xFFEAA000), (0xFC00, 0xFF800000), (0x8000, 0x80000000)],
        'f16_narrow': [(0x40490FDB, 0x4248), (0x402DF854, 0x4170), (0x40005000, 0x4002), (0x40007000, 0x4004), (0xC77FF000, 0xFC00), (0x36060000, 0x0022),
                       (0x360A0000, 0x0022), (0x33000000, 0x0000), (0xB3000001, 0x8001), (0x7F812000, 0x7E09), (0x47800000, 0x7C00), (0x32FFFFFF, 0x0000), (0x13FC00000, 0x3E00)],
        'f16_roundtrip': [(0x0155, 0x0155), (0x7C01, 0x7E01), (0xFDFF, 0xFFFF), (0xABCDEF0123453555, 0x3555)]}
bad = 0
for name, pairs in HAND.items():
    for x, r in pairs:
        ok = holds(name, x, r) and not holds(name, x, r + 1) and (r == 0 or not holds(name, x, r - 1))
        bad += not ok
        if not ok: print('READER SELF-CHECK FAILED', name, hex(x), hex(r))
shapes = {}
for name in EXPORTS:
    for r in desc['exports'][name]: shapes[r['shape']] = shapes.get(r['shape'], 0) + 1
print('clauses:', {n: len(desc['exports'][n]) for n in EXPORTS}, 'axioms==source:', desc['axioms_equal_source_clauses'], 'shapes:', shapes, 'hand pairs failing the reader self-check:', bad)
