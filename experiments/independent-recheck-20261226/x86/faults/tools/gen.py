# Generates (1) C-ABI export variants of the two published sources, (2) my planted faults, (3) copies of the authors' controls.
from pathlib import Path
import hashlib, json, shutil
X = Path('<work>/x86')
Q = X/'c2/rattle/experiments/x86-integer-semantics/qualification'
sem = (Q/'checked-v3/semantics.rt').read_text(); fl = (Q/'flags-v1/flags.rt').read_text()
lib = (Q/'checked-v3/Lib.antt').read_text()
def sha(s): return hashlib.sha256(s.encode()).hexdigest()
man = {}
# (1) export variants: only change = '#[unsafe(no_mangle)]' + 'pub extern "C" fn' on every pub fn (contracts/bodies untouched)
for src, d, n, k in [(sem, 'b/v3x', 'semantics', 10), (fl, 'b/flx', 'flags', 11)]:
    assert src.count('\npub fn ') == k, (n, src.count('\npub fn '))
    out = src.replace('\npub fn ', '\n#[unsafe(no_mangle)]\npub extern "C" fn ')
    (X/d/(n + '.rt')).write_text(out); (X/d/'Lib.antt').write_text(lib); man[d + '/' + n + '.rt'] = sha(out)
def mut(src, d, name, old, new, kind):
    assert src.count(old) == 1, (name, src.count(old))
    out = src.replace(old, new); assert out != src
    (X/d/(name + '.rt')).write_text(out); (X/d/'Lib.antt').write_text(lib)
    man[d + '/' + name + '.rt'] = {'sha256': sha(out), 'kind': kind, 'old': old, 'new': new}
B = 'body-only fault (contract unchanged): must be rejected'
# ---- faults in checked-v3/semantics.rt
mut(sem, 'm/v3', 'sbb8_swapped_operands', '{ 256 + a - b - c }', '{ 256 + b - a - c }', B)
mut(sem, 'm/v3', 'sbb16_borrow_in_ignored', '{ 65536 + a - b - c }', '{ 65536 + a - b }', B)
mut(sem, 'm/v3', 'sbb32_carry_out_dropped', '{ 4294967296 + a - b - c }', '{ (4294967296 + a - b - c) % 4294967296 }', B)
mut(sem, 'm/v3', 'adc32_carry_out_dropped', ' ensures exact { result ≡ a + b + c }\n{ a + b + c }\n#[total]\npub fn subborrow32', ' ensures exact { result ≡ a + b + c }\n{ (a + b + c) % 4294967296 }\n#[total]\npub fn subborrow32', B)
mut(sem, 'm/v3', 'ah_clobbers_al', '{ (root / 65536) * 65536 + v * 256 + root % 256 }', '{ (root / 65536) * 65536 + v * 256 }', B)
mut(sem, 'm/v3', 'ah_clears_upper48', '{ (root / 65536) * 65536 + v * 256 + root % 256 }', '{ v * 256 + root % 256 }', B)
mut(sem, 'm/v3', 'ax_zero_extends', '{ (root / 65536) * 65536 + v }', '{ v }', B)
mut(sem, 'm/v3', 'sbb8_carry_bound_dropped', 'pub fn subborrow8(a:u64,b:u64,c:u64) -> u64\n requires { a < 256 × b < 256 × c < 2 }', 'pub fn subborrow8(a:u64,b:u64,c:u64) -> u64\n requires { a < 256 × b < 256 }', 'precondition weakened (body and ensures unchanged): must be rejected')
mut(sem, 'm/v3', 'equiv_adc8_reordered', ' ensures exact { result ≡ a + b + c }\n{ a + b + c }\n#[total]\npub fn subborrow8', ' ensures exact { result ≡ a + b + c }\n{ c + b + a }\n#[total]\npub fn subborrow8', 'equivalent rewrite (control): should be ACCEPTED')
# ---- faults in flags-v1/flags.rt
mut(fl, 'm/fl', 'sbb_carry_out_ignores_borrow_in', '{ 1 - (256 + a - b - c) / 256 }', '{ 1 - (256 + a - b) / 256 }', B)
mut(fl, 'm/fl', 'sub_overflow_uses_add_rule', '{ overflow_shifted(256 + signed_bias8(a) - signed_bias8(b) - c) }', '{ overflow_shifted(signed_bias8(a) + signed_bias8(b) + c) }', B)
mut(fl, 'm/fl', 'add_overflow_ignores_carry_in', '{ overflow_shifted(signed_bias8(a) + signed_bias8(b) + c) }', '{ overflow_shifted(signed_bias8(a) + signed_bias8(b)) }', B)
P = '(r % 2 + (r / 2) % 2 + (r / 4) % 2 + (r / 8) % 2 + (r / 16) % 2 + (r / 32) % 2 + (r / 64) % 2 + (r / 128) % 2) % 2'
P7 = '(r % 2 + (r / 2) % 2 + (r / 4) % 2 + (r / 8) % 2 + (r / 16) % 2 + (r / 32) % 2 + (r / 64) % 2) % 2'
mut(fl, 'm/fl', 'parity_ignores_bit7', '\n{ 1 - (' + P + ') }', '\n{ 1 - (' + P7 + ') }', B)
mut(fl, 'm/fl', 'parity_odd_instead_of_even', '\n{ 1 - (' + P + ') }', '\n{ ' + P + ' }', B)
mut(fl, 'm/fl', 'aux_carry_ignores_carry_in', '{ (a % 16 + b % 16 + c) / 16 }', '{ (a % 16 + b % 16) / 16 }', B)
mut(fl, 'm/fl', 'aux_borrow_ignores_borrow_in', '{ 1 - (16 + a % 16 - b % 16 - c) / 16 }', '{ 1 - (16 + a % 16 - b % 16) / 16 }', B)
mut(fl, 'm/fl', 'sign_from_bit6', '{ r / 128 }', '{ (r / 64) % 2 }', B)
mut(fl, 'm/fl', 'zero_inverted', '{ if r == 0 {1} else {0} }', '{ if r == 0 {0} else {1} }', B)
# consistent (contract AND body) variant that is NOT x86: AF for SUB/SBB ignores the subtrahend nibble; main's single auxsub8 witness still holds
old_c = ' ensures exact { result ≡ 1 - (16 + a % 16 - b % 16 - c) / 16 }\n ensures bit { result < 2 }\n{ 1 - (16 + a % 16 - b % 16 - c) / 16 }'
new_c = ' ensures exact { result ≡ 1 - (16 + a % 16 - c) / 16 }\n ensures bit { result < 2 }\n{ 1 - (16 + a % 16 - c) / 16 }'
mut(fl, 'm/fl', 'consistent_not_x86_auxsub', old_c, new_c, 'contract AND body changed together to a non-x86 AF rule: shows what the theorem does not pin down (expected ACCEPTED)')
# (3) authors' controls, copied byte-exact
for d, names in [('checked-v3', ['clear_al_upper', 'lost_carry', 'preserve_eax_upper']), ('flags-v1', ['bad_carry', 'bad_overflow', 'bad_parity'])]:
    t = 'a/v3' if d == 'checked-v3' else 'a/fl'
    for n in names: shutil.copyfile(Q/d/(n + '.rt'), X/t/(n + '.rt'))
    (X/t/'Lib.antt').write_text(lib)
(X/'tools/gen_manifest.json').write_text(json.dumps(man, indent=1, ensure_ascii=False) + '\n')
print('generated', len(man), 'files')
