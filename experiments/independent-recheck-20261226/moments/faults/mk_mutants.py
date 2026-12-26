#!/usr/bin/env python3
"""Write mutant copies of the published native-qualification/moments.rt. One exact text edit each."""
import hashlib, json
from pathlib import Path
W = Path('<work>/moments')
src = (W / 'c_493211f9/native-qualification/moments.rt').read_text()
assert hashlib.sha256(src.encode()).hexdigest() == '078795f519d1938817ce8746173eb49465ce3b3617f784e1fc883322e782d040'
MS = 'requires { a + b ≤ 32768 }\n    ensures { result ≡ a + b }\n{ a + b }'
CM = 'let r: u64 = sx * sy;\n    if l >= r { l - r } else { r - l }'
muts = [
 # (name, kind, old, new, why)  kind: A = authors' named mutant, M = mine must-reject, K = mine control must-accept
 ('bad_square', 'A', '{ q + x * x }', '{ q + x }', 'authors: square sum adds x not x*x'),
 ('bad_scatter', 'A', '{ n * q - s * s }', '{ n * q }', 'authors: scatter numerator drops s*s'),
 ('bad_gram', 'A', 'if c * c <= dx * dy', 'if c * c < dx * dy', 'authors: gram gate strict at equality'),
 ('m01_cov_sign_swapped', 'M', 'if l == r { 0 } else if l > r { 1 } else { 2 }', 'if l == r { 0 } else if l > r { 2 } else { 1 }', 'covariance sign codes swapped (wrong sign)'),
 ('m02_cov_mag_plus', 'M', 'if l >= r { l - r } else { r - l }', 'if l >= r { l + r } else { r - l }', 'covariance magnitude adds instead of subtracts (wrong sign in identity)'),
 ('m03_scatter_nonneg_strict', 'M', 'if s * s <= n * q { 1 } else { 0 }', 'if s * s < n * q { 1 } else { 0 }', 'off-by-one: zero scatter rejected'),
 ('m04_sample_den_lower_bound', 'M', 'requires { 2 ≤ n × n ≤ 64 }', 'requires { 1 ≤ n × n ≤ 64 }', 'off-by-one precondition: n=1 gives denominator 0, ensures 1<=result false'),
 ('m05_gram_overflow_bound', 'M', 'c ≤ 1073741824 }', 'c ≤ 4294967296 }', 'bound 2^32 lets c*c overflow u64'),
 ('m06_append_product_wrong_cross', 'M', '{ p + x * y }', '{ p + x * x }', 'cross product replaced by square'),
 ('m07_merge_sum_drops_b', 'M', MS, MS[:-len('{ a + b }')] + '{ a }', 'merge drops the second summand'),
 ('m08_pop_den_is_sample', 'M', '{ n * n }', '{ n * (n - 1) }', 'population denominator computed as sample denominator'),
 ('m09_scatter_num_unguarded', 'M', ' × s * s ≤ n * q }\n    ensures { result ≡ n * q - s * s }', ' }\n    ensures { result ≡ n * q - s * s }', 'precondition s*s<=n*q removed: subtraction may underflow'),
 ('m10_append_count_wrong_at_max', 'M', '{ n + 1 }', '{ if n == 63 { 0 } else { n + 1 } }', 'wrong only at upper edge n=63 of the domain'),
 ('m11_scatter_num_swapped', 'M', '{ n * q - s * s }', '{ s * s - n * q }', 'scatter numerator with operands swapped'),
 ('m12_cov_mag_drops_cross', 'M', CM, CM.replace('sx * sy', 'sx * sx'), 'covariance magnitude uses sx*sx in place of cross term sx*sy'),
 ('m13_gram_inverted', 'M', 'if c * c <= dx * dy { 1 } else { 0 }', 'if c * c <= dx * dy { 0 } else { 1 }', 'gram gate inverted'),
 ('m14_gram_c_not_squared', 'M', 'if c * c <= dx * dy', 'if c <= dx * dy', 'gram gate compares c, not c*c'),
 ('m15_scatter_num_claims_positive', 'M', 'ensures { result ≡ n * q - s * s }', 'ensures { result ≡ n * q - s * s × 1 ≤ result }', 'contract claims strictly positive scatter (false for equal observations)'),
 ('k01_append_count_wrong_outside_domain', 'K', '{ n + 1 }', '{ if n == 64 { 0 } else { n + 1 } }', 'control: differs only at n=64, outside requires n<=63; must be accepted'),
 ('k02_gram_bound_just_fits', 'K', 'c ≤ 1073741824 }', 'c ≤ 4294967295 }', 'control: bound 2^32-1 still fits u64; must be accepted'),
]
out = []
for name, kind, old, new, why in muts:
    assert src.count(old) == 1, (name, src.count(old))
    t = src.replace(old, new); assert t != src
    p = W / 'mut' / (name + '.rt')
    if not p.exists(): p.write_text(t)
    assert p.read_text() == t
    out.append({'name': name, 'kind': kind, 'old': old, 'new': new, 'why': why, 'bytes': len(t.encode()), 'sha256': hashlib.sha256(t.encode()).hexdigest()})
(W / 'mutants_manifest.json').write_text(json.dumps(out, indent=1, ensure_ascii=False) + '\n')
for o in out: print(o['kind'], o['name'], o['bytes'], o['sha256'][:16])
