#!/usr/bin/env python3
"""contract_check.py - are the proved contracts tight?  An extra test, not a proof.

    python3 -B contract_check.py            reads f16conv.so.axioms, writes contract_check.c
    gcc -O2 -o contract_check contract_check.c -ldl
    ./contract_check ./f16conv.so contract_check.json

The prover shows that the source satisfies every clause. It does not show that the
clauses say enough: a clause with a premise that can never hold would be proved as well.
This program reads the clauses of the three exports from f16conv.so.axioms (the text that the
build emitted), translates each one mechanically into C, and has the generated program
check, with the library loaded by dlopen:

  holds    every clause is true of the library's result              (expected: proved for the source)
  tight    the result plus one and the result minus one each break some clause
  unique   for a list of arguments, among ALL values below the 'fits' bound exactly one
           satisfies every clause, and it is the library's result

Clause arithmetic is over the natural numbers: '-' stops at 0. The translation uses unsigned
64-bit C arithmetic and is refused unless interval bounds show that no subterm can reach 2^64.
The translator itself is checked first on the hand-made pairs of the self-test (gen_f16.py):
each expected value must satisfy the clauses and its two neighbours must not.
"""
import re, sys

EQ, LE, AND, IMP = '\u2261', '\u2264', '\u00d7', '\u2192'
TOKEN = re.compile(r'\s*(\d+|[A-Za-z_]\w*|[()+\-*/%<]|' + '|'.join((EQ, LE, AND, IMP)) + ')')
NAT, BOOL = ('num', 'var', 'add', 'monus', 'mul', 'div', 'mod'), ('eq', 'le', 'lt', 'and', 'imp')


def tokenize(text):
    text, pos, out = text.strip(), 0, []
    while pos < len(text):
        m = TOKEN.match(text, pos)
        if not m:
            raise SyntaxError('cannot read the clause at: ' + text[pos:pos + 40])
        out.append(m.group(1)); pos = m.end()
    return out


class Parser:
    """implication (right) < conjunction < comparison < + - < * / % < atom"""
    def __init__(self, tokens): self.t, self.i = tokens, 0
    def peek(self): return self.t[self.i] if self.i < len(self.t) else None
    def take(self): self.i += 1; return self.t[self.i - 1]
    def impl(self):
        left = self.conj()
        if self.peek() == IMP:
            self.take(); return ('imp', left, self.impl())
        return left
    def conj(self):
        left = self.cmp()
        while self.peek() == AND:
            self.take(); left = ('and', left, self.cmp())
        return left
    def cmp(self):
        left = self.add()
        if self.peek() in (EQ, LE, '<'):
            return ({EQ: 'eq', LE: 'le', '<': 'lt'}[self.take()], left, self.add())
        return left
    def add(self):
        left = self.mul()
        while self.peek() in ('+', '-'):
            left = ('add' if self.take() == '+' else 'monus', left, self.mul())
        return left
    def mul(self):
        left = self.atom()
        while self.peek() in ('*', '/', '%'):
            left = ({'*': 'mul', '/': 'div', '%': 'mod'}[self.take()], left, self.atom())
        return left
    def atom(self):
        tok = self.take()
        if tok == '(':
            inner = self.impl()
            if self.take() != ')':
                raise SyntaxError('expected )')
            return inner
        if tok.isdigit():
            return ('num', int(tok))
        if tok in ('x', 'result'):
            return ('var', tok)
        raise SyntaxError('unexpected ' + repr(tok))


def parse(text):
    p = Parser(tokenize(text)); tree = p.impl()
    if p.peek() is not None:
        raise SyntaxError('trailing ' + repr(p.peek()))
    check_kinds(tree, BOOL)
    return tree


def check_kinds(node, want):
    assert node[0] in want, (node[0], want)
    if node[0] in ('num', 'var'):
        return
    inner = BOOL if node[0] in ('and', 'imp') else NAT
    check_kinds(node[1], inner); check_kinds(node[2], inner)
    if node[0] in ('div', 'mod'):
        assert node[2][0] == 'num' and node[2][1] > 0, 'divisor must be a non-zero literal'


def bound(node, limits):
    """Largest value a natural-number subterm can take; refuses anything that could reach 2^64."""
    k = node[0]
    if k == 'num': return node[1]
    if k == 'var': return limits[node[1]]
    a, b = bound(node[1], limits), bound(node[2], limits)
    if k in BOOL: return 1
    v = {'add': a + b, 'monus': a, 'mul': a * b, 'div': a // max(b, 1), 'mod': min(a, b - 1)}[k]
    assert v < 2 ** 64, 'a subterm could wrap in 64 bits'
    return v


def value(node, env):
    """The clause over the naturals, in Python (used to check the translator on the hand-made pairs)."""
    k = node[0]
    if k == 'num': return node[1]
    if k == 'var': return env[node[1]]
    a = value(node[1], env)
    if k == 'imp': return (not a) or value(node[2], env)
    if k == 'and': return a and value(node[2], env)
    b = value(node[2], env)
    return {'add': lambda: a + b, 'monus': lambda: max(a - b, 0), 'mul': lambda: a * b, 'div': lambda: a // b, 'mod': lambda: a % b,
            'eq': lambda: a == b, 'le': lambda: a <= b, 'lt': lambda: a < b}[k]()


def c_text(node):
    k = node[0]
    if k == 'num': return 'UINT64_C(%d)' % node[1]
    if k == 'var': return node[1]
    a, b = c_text(node[1]), c_text(node[2])
    return {'add': '(%s + %s)', 'monus': 'monus(%s, %s)', 'mul': '(%s * %s)', 'div': '(%s / %s)', 'mod': '(%s %% %s)',
            'eq': '(%s == %s)', 'le': '(%s <= %s)', 'lt': '(%s < %s)', 'and': '(%s && %s)', 'imp': '(!%s || %s)'}[k] % (a, b)


def read_axioms(path):
    """{export: [(clause name, clause text)]} from the build's .so.axioms file."""
    exports, current = {}, None
    for line in open(path, encoding='utf-8'):
        m = re.match(r'\s*pub extern "C" fn (\w+)\(x: u64\) -> u64\s*$', line)
        if m:
            current = exports.setdefault(m.group(1), []); continue
        m = re.match(r'\s*ensures (\w+) \{ (.*) \}\s*$', line)
        if m and current is not None:
            current.append((m.group(1), m.group(2))); continue
        if line.strip() == '{':
            current = None
    return exports


LIMITS = {  # the largest candidate result that the generated program ever tries, plus one
    'f16_widen': {'x': 2 ** 64 - 1, 'result': 2 ** 33},
    'f16_narrow': {'x': 2 ** 64 - 1, 'result': 2 ** 17},
    'f16_roundtrip': {'x': 2 ** 64 - 1, 'result': 2 ** 17},
}

C_HEAD = r'''/* contract_check.c - GENERATED by contract_check.py from f16conv.so.axioms; do not edit.
 * Extra test: the proved clauses hold of the library's results and pin them down.
 *   build: gcc -O2 -o contract_check contract_check.c -ldl
 *   run:   ./contract_check ./f16conv.so contract_check.json
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef uint64_t (*fn_t)(uint64_t);
static inline uint64_t monus(uint64_t a, uint64_t b) { return a >= b ? a - b : 0; }   /* '-' on the naturals */
'''

C_TAIL = r'''
static const uint32_t K[64] = {
    0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
    0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
    0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
    0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
    0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
    0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
    0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
    0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2 };
#define ROR(x, n) (((x) >> (n)) | ((x) << (32 - (n))))
static void sha_block(uint32_t h[8], const uint8_t *p) {
    uint32_t w[64], a[8];
    for (int i = 0; i < 16; i++) w[i] = (uint32_t)p[4*i] << 24 | (uint32_t)p[4*i+1] << 16 | (uint32_t)p[4*i+2] << 8 | p[4*i+3];
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = ROR(w[i-15], 7) ^ ROR(w[i-15], 18) ^ (w[i-15] >> 3);
        uint32_t s1 = ROR(w[i-2], 17) ^ ROR(w[i-2], 19) ^ (w[i-2] >> 10);
        w[i] = w[i-16] + s0 + w[i-7] + s1;
    }
    memcpy(a, h, sizeof a);
    for (int i = 0; i < 64; i++) {
        uint32_t S1 = ROR(a[4], 6) ^ ROR(a[4], 11) ^ ROR(a[4], 25), ch = (a[4] & a[5]) ^ (~a[4] & a[6]);
        uint32_t t1 = a[7] + S1 + ch + K[i] + w[i];
        uint32_t S0 = ROR(a[0], 2) ^ ROR(a[0], 13) ^ ROR(a[0], 22), mj = (a[0] & a[1]) ^ (a[0] & a[2]) ^ (a[1] & a[2]);
        uint32_t t2 = S0 + mj;
        a[7] = a[6]; a[6] = a[5]; a[5] = a[4]; a[4] = a[3] + t1; a[3] = a[2]; a[2] = a[1]; a[1] = a[0]; a[0] = t1 + t2;
    }
    for (int i = 0; i < 8; i++) h[i] += a[i];
}
static int sha256_file(const char *path, char hex[65], uint64_t *bytes) {
    uint32_t h[8] = {0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
    uint8_t buf[64]; uint64_t total = 0; size_t n;
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    while ((n = fread(buf, 1, 64, f)) == 64) { sha_block(h, buf); total += 64; }
    total += n; fclose(f);
    buf[n++] = 0x80;
    if (n > 56) { memset(buf + n, 0, 64 - n); sha_block(h, buf); n = 0; }
    memset(buf + n, 0, 56 - n);
    uint64_t bits = total * 8;
    for (int i = 0; i < 8; i++) buf[56 + i] = (uint8_t)(bits >> (56 - 8 * i));
    sha_block(h, buf);
    for (int i = 0; i < 8; i++) sprintf(hex + 8 * i, "%08x", h[i]);
    *bytes = total;
    return 0;
}
static uint64_t rng_state = 0x243F6A8885A308D3ull;
static uint64_t rng(void) { rng_state ^= rng_state >> 12; rng_state ^= rng_state << 25; rng_state ^= rng_state >> 27; return rng_state * 0x2545F4914F6CDD1Dull; }
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

/* fraction fields for the 'unique' sweep of f16_narrow: edges, ties of every divisor, then random */
static uint32_t sweep_fraction(int i) {
    static const uint32_t fixed[24] = {0, 1, 2, 3, 0x7FFFFF, 0x7FFFFE, 0x400000, 0x3FFFFF, 0x400001, 0x200000, 0x600000, 0x1000,
                                       0x0FFF, 0x1001, 0x3000, 0x2FFF, 0x3001, 0x7FE000, 0x7FF000, 0x7FEFFF, 0x7FF001, 0x7FC000, 0x2000, 0x6000};
    if (i < 24) return fixed[i];
    if (i < 64) return (uint32_t)((uint64_t)(2 * ((i - 24) % 4) + 1) << (12 + (i - 24) / 4)) & 0x7FFFFF;   /* odd multiples of 2^12 .. 2^21 */
    return (uint32_t)(rng() >> 41);
}

typedef struct { uint64_t arguments, clause_false, plus_one_ok, minus_one_ok, flip_ok, sweep_arguments, sweep_candidates, sweep_exactly_one, sweep_other; int first_false; uint64_t first_false_x; } tally_t;
static void put(FILE *o, const char *name, int clauses, const tally_t *t, int last) {
    fprintf(o, "  \"%s\": {\n    \"clauses\": %d,\n    \"arguments\": %llu,\n    \"arguments_where_a_clause_is_false_of_the_result\": %llu,\n"
               "    \"arguments_where_result_plus_one_satisfies_every_clause\": %llu,\n    \"arguments_where_result_minus_one_satisfies_every_clause\": %llu,\n",
            name, clauses, (unsigned long long)t->arguments, (unsigned long long)t->clause_false, (unsigned long long)t->plus_one_ok, (unsigned long long)t->minus_one_ok);
    if (t->flip_ok != (uint64_t)-1) fprintf(o, "    \"one_bit_changes_of_the_result_that_satisfy_every_clause\": %llu,\n", (unsigned long long)t->flip_ok);
    fprintf(o, "    \"unique_sweep\": {\"arguments\": %llu, \"candidate_values_each\": %llu, \"arguments_with_exactly_one_value_and_it_is_the_result\": %llu, \"arguments_failing\": %llu}\n  }%s\n",
            (unsigned long long)t->sweep_arguments, (unsigned long long)t->sweep_candidates, (unsigned long long)t->sweep_exactly_one, (unsigned long long)t->sweep_other, last ? "" : ",");
}

int main(int argc, char **argv) {
    if (argc != 3) { fprintf(stderr, "usage: %s LIBRARY.so OUT.json\n", argv[0]); return 2; }
    void *lib = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!lib) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 2; }
    fn_t widen = (fn_t)dlsym(lib, "f16_widen"), narrow = (fn_t)dlsym(lib, "f16_narrow"), roundtrip = (fn_t)dlsym(lib, "f16_roundtrip");
    if (!widen || !narrow || !roundtrip) { fprintf(stderr, "dlsym: %s\n", dlerror()); return 2; }
    Dl_info info; char real[4096], hex[65]; uint64_t bytes = 0;
    if (!dladdr((void *)narrow, &info) || !realpath(info.dli_fname, real) || sha256_file(real, hex, &bytes)) { fprintf(stderr, "cannot hash the loaded library\n"); return 2; }
    const char *base = strrchr(real, '/'); base = base ? base + 1 : real;
    fprintf(stderr, "loaded %s (%llu bytes) sha256 %s\n", base, (unsigned long long)bytes, hex);
    static tally_t tw, tn, tr; double t0 = now();
    tw.first_false = tn.first_false = tr.first_false = -1; tn.flip_ok = tr.flip_ok = (uint64_t)-1;

    /* f16_widen: every binary16 pattern; neighbours and every one-bit change of the 32-bit result */
    for (uint64_t x = 0; x < 65536; x++) {
        uint64_t r = widen(x);
        tw.arguments++;
        if (!f16_widen_holds(x, r)) { if (!tw.clause_false++) { tw.first_false = f16_widen_broken(x, r); tw.first_false_x = x; } }
        if (f16_widen_holds(x, r + 1)) tw.plus_one_ok++;
        if (r > 0 && f16_widen_holds(x, r - 1)) tw.minus_one_ok++;
        for (int bit = 0; bit < 32; bit++) if (f16_widen_holds(x, r ^ (UINT64_C(1) << bit))) tw.flip_ok++;
    }
    /* f16_roundtrip: every binary16 pattern; all 65,536 candidate values for each */
    for (uint64_t x = 0; x < 65536; x++) {
        uint64_t r = roundtrip(x), ok = 0, is_r = 0;
        tr.arguments++;
        if (!f16_roundtrip_holds(x, r)) { if (!tr.clause_false++) { tr.first_false = f16_roundtrip_broken(x, r); tr.first_false_x = x; } }
        if (f16_roundtrip_holds(x, r + 1)) tr.plus_one_ok++;
        if (r > 0 && f16_roundtrip_holds(x, r - 1)) tr.minus_one_ok++;
        for (uint64_t c = 0; c < 65536; c++) if (f16_roundtrip_holds(x, c)) { ok++; is_r += c == r; }
        tr.sweep_arguments++; tr.sweep_candidates = 65536;
        if (ok == 1 && is_r == 1) tr.sweep_exactly_one++; else tr.sweep_other++;
    }
    fprintf(stderr, "widen and roundtrip done, %.0f s\n", now() - t0);
    /* f16_narrow: all 65,536 candidate values for 65,536 chosen arguments (2 signs x 256 exponents x 128 fractions) */
    for (uint32_t s = 0; s < 2; s++) for (uint32_t e = 0; e < 256; e++) for (int i = 0; i < 128; i++) {
        uint64_t x = (uint64_t)s << 31 | (uint64_t)e << 23 | sweep_fraction(i), r = narrow(x), ok = 0, is_r = 0;
        for (uint64_t c = 0; c < 65536; c++) if (f16_narrow_holds(x, c)) { ok++; is_r += c == r; }
        tn.sweep_arguments++; tn.sweep_candidates = 65536;
        if (ok == 1 && is_r == 1) tn.sweep_exactly_one++; else tn.sweep_other++;
    }
    fprintf(stderr, "narrow sweep done, %.0f s\n", now() - t0);
    /* f16_narrow: every binary32 pattern; the result and its two neighbours */
    for (uint64_t x = 0; x < 4294967296ull; x++) {
        uint64_t r = narrow(x);
        tn.arguments++;
        if (!f16_narrow_holds(x, r)) { if (!tn.clause_false++) { tn.first_false = f16_narrow_broken(x, r); tn.first_false_x = x; } }
        if (f16_narrow_holds(x, r + 1)) tn.plus_one_ok++;
        if (r > 0 && f16_narrow_holds(x, r - 1)) tn.minus_one_ok++;
        if ((x & 0x0FFFFFFF) == 0x0FFFFFFF) fprintf(stderr, "narrow %llu / 4294967296 done, %.0f s\n", (unsigned long long)(x + 1), now() - t0);
    }
    int good = !(tw.clause_false | tw.plus_one_ok | tw.minus_one_ok | tw.flip_ok | tn.clause_false | tn.plus_one_ok | tn.minus_one_ok | tn.sweep_other
                 | tr.clause_false | tr.plus_one_ok | tr.minus_one_ok | tr.sweep_other);
    FILE *o = fopen(argv[2], "w");
    if (!o) { perror(argv[2]); return 2; }
    fprintf(o, "{\n  \"what\": \"extra test: the clauses printed in f16conv.so.axioms, translated to C, evaluated on the loaded library's results\",\n");
    fprintf(o, "  \"library\": {\"file\": \"%s\", \"bytes\": %llu, \"sha256\": \"%s\", \"loaded_with\": \"dlopen\"},\n", base, (unsigned long long)bytes, hex);
    fprintf(o, "  \"clauses_read_from\": {\"file\": \"f16conv.so.axioms\", \"sha256\": \"%s\"},\n", AXIOMS_SHA256);
    put(o, "f16_widen", N_f16_widen, &tw, 0); put(o, "f16_narrow", N_f16_narrow, &tn, 0); put(o, "f16_roundtrip", N_f16_roundtrip, &tr, 0);
    fprintf(o, "  \"first_false_clause\": {\"f16_widen\": %d, \"f16_narrow\": %d, \"f16_roundtrip\": %d},\n", tw.first_false, tn.first_false, tr.first_false);
    fprintf(o, "  \"clauses_hold_and_pin_the_result\": %s,\n  \"seconds\": %.1f\n}\n", good ? "true" : "false", now() - t0);
    fclose(o);
    fprintf(stderr, "done: %s\n", good ? "every clause holds and the result is pinned" : "PROBLEM, see the json");
    return good ? 0 : 1;
}
'''


def main():
    import hashlib
    axioms = sys.argv[1] if len(sys.argv) > 1 else 'f16conv.so.axioms'
    exports = read_axioms(axioms)
    assert sorted(exports) == ['f16_narrow', 'f16_roundtrip', 'f16_widen'], sorted(exports)
    trees = {name: [(cn, parse(text)) for cn, text in clauses] for name, clauses in exports.items()}
    for name, clauses in trees.items():
        for cn, tree in clauses:
            bound(tree, LIMITS[name])

    # check the translator on the hand-made pairs of the self-test
    import gen_f16
    checked = 0
    for name, tests in (('f16_widen', gen_f16.TESTS_WIDEN), ('f16_narrow', gen_f16.TESTS_NARROW), ('f16_roundtrip', gen_f16.TESTS_ROUNDTRIP)):
        for arg, want, note in tests:
            x, r = int(arg, 16), int(want, 16)
            holds = lambda cand: all(value(tree, {'x': x, 'result': cand}) for _, tree in trees[name])
            assert holds(r), (name, arg, want, 'expected value breaks a clause')
            assert not holds(r + 1) and (r == 0 or not holds(r - 1)), (name, arg, want, 'a neighbour satisfies every clause')
            checked += 1

    out = [C_HEAD, '#define AXIOMS_SHA256 "%s"\n' % hashlib.sha256(open(axioms, 'rb').read()).hexdigest()]
    for name in ('f16_widen', 'f16_narrow', 'f16_roundtrip'):
        clauses = trees[name]
        out.append('\n#define N_%s %d\n' % (name, len(clauses)))
        out.append('static inline int %s_holds(uint64_t x, uint64_t result) {\n    return ' % name)
        out.append('\n        && '.join('%s /* %s */' % (c_text(tree), cn) for cn, tree in clauses) + ';\n}\n')
        out.append('static int %s_broken(uint64_t x, uint64_t result) {   /* index of the first false clause, -1 if none */\n' % name)
        for i, (cn, tree) in enumerate(clauses):
            out.append('    if (!%s) return %d;   /* %s */\n' % (c_text(tree), i, cn))
        out.append('    return -1;\n}\n')
    out.append(C_TAIL)
    with open('contract_check.c', 'w', encoding='utf-8') as fh:
        fh.write(''.join(out))
    print('contract_check.c written: clauses', {k: len(v) for k, v in trees.items()}, '; translator checked on', checked, 'hand-made pairs')


if __name__ == '__main__':
    main()
