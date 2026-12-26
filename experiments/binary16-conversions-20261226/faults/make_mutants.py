#!/usr/bin/env python3
"""make_mutants.py - writes mutants.json: one-edit copies of f16conv.rt that must FAIL the theorem stage.

Each entry replaces exactly one piece of text (checked to occur exactly once in the source).
build.py --only-mutants (through the gate) writes each copy to mutants/NAME.rt, runs the theorem
stage on it and records the return code and the first failing goal in mutants_receipt.json.

  code mutants      the code is wrong, the contracts are untouched: the function's own proof must fail
  contract mutants  the code is right, one contract says more than is true, or less than a caller needs
"""
import json

LE, IMP, EQ, AND = '\u2264', '\u2192', '\u2261', '\u00d7'
E32 = '(((x % 4294967296) / 8388608) % 256)'
MUTANTS = [
    # ---- the six asked for
    dict(name='m1_ties_round_up', kind='code',
         what='rne13 rounds every tie up (r >= half) instead of to even',
         old='    if r > 4096 {\n        q + 1', new='    if r >= 4096 {\n        q + 1'),
    dict(name='m2_no_rounding_increment', kind='code',
         what='narrow_normal truncates the fraction (f / 8192) instead of rounding it',
         old='    s * 32768 + (e - 112) * 1024 + rne13(f)', new='    s * 32768 + (e - 112) * 1024 + f / 8192'),
    dict(name='m3_exponent_bias_111', kind='code',
         what='narrow_normal subtracts an exponent bias of 111 instead of 112',
         old='    s * 32768 + (e - 112) * 1024 + rne13(f)', new='    s * 32768 + (e - 111) * 1024 + rne13(f)'),
    dict(name='m4_widen_fraction_scale_4096', kind='code',
         what='widen_normal scales the fraction by 4096 instead of 8192',
         old='{\n    s * 2147483648 + (e + 112) * 8388608 + f * 8192\n}', new='{\n    s * 2147483648 + (e + 112) * 8388608 + f * 4096\n}'),
    dict(name='m5_nan_quiet_bit_left_out', kind='code',
         what='narrow32 does not force the quiet bit (512) of a NaN',
         old='            s * 32768 + 31744 + 512 + (f / 8192) % 512', new='            s * 32768 + 31744 + (f / 8192) % 512'),
    dict(name='m6_subnormal_arm_wrong_divisor', kind='code',
         what='narrow_subnormal rounds the arm e == 108 with the divisor of e == 109 (rne17 instead of rne18)',
         old='    } else if e == 108 {\n        s * 32768 + rne18(8388608 + f)', new='    } else if e == 108 {\n        s * 32768 + rne17(8388608 + f)'),
    # ---- more code mutants, on the widening side
    dict(name='m7_widen_exponent_bias_111', kind='code',
         what='widen_normal adds an exponent bias of 111 instead of 112',
         old='{\n    s * 2147483648 + (e + 112) * 8388608 + f * 8192\n}', new='{\n    s * 2147483648 + (e + 111) * 8388608 + f * 8192\n}'),
    dict(name='m8_widen_nan_quiet_bit_left_out', kind='code',
         what='widen16 does not force the quiet bit (4194304) of a NaN',
         old='        s * 2147483648 + 2139095040 + 4194304 + (f % 512) * 8192', new='        s * 2147483648 + 2139095040 + (f % 512) * 8192'),
    dict(name='m9_widen_subnormal_arm_wrong_scale', kind='code',
         what='widen_subnormal scales the arm 16 <= f < 32 by 262144 instead of 524288',
         old='        s * 2147483648 + 897581056 + (f - 16) * 524288', new='        s * 2147483648 + 897581056 + (f - 16) * 262144'),
    # ---- contract mutants: they show that the round trip is proved from the two contracts alone
    dict(name='c1_roundtrip_claims_a_nan', kind='contract',
         what='f16_roundtrip claims that the signalling NaN 0x7C01 also comes back unchanged (31745 instead of 31744)',
         old=f'ensures same {{ x % 32768 {LE} 31744 {IMP}', new=f'ensures same {{ x % 32768 {LE} 31745 {IMP}'),
    dict(name='c2_widen_contract_silent_on_e1', kind='contract',
         what='the contract of f16_widen no longer says what a normal number with exponent field 1 becomes (2 <= e instead of 1 <= e); the code is unchanged',
         old=f'ensures case_normal {{ 1 {LE} (((x % 65536) / 1024) % 32) {AND}', new=f'ensures case_normal {{ 2 {LE} (((x % 65536) / 1024) % 32) {AND}'),
    dict(name='c3_narrow_contract_loose_bound', kind='contract',
         what='the contract of f16_narrow bounds a normal result from below by a whole step (8192) instead of half a step (4096); still true, the code is unchanged',
         old=f'- 112) * 1024)) * 8192 + 4096 }}\n    ensures normal_tie {{ 113 {LE} {E32}', new=f'- 112) * 1024)) * 8192 + 8192 }}\n    ensures normal_tie {{ 113 {LE} {E32}'),
]

if __name__ == '__main__':
    src = open('f16conv.rt', encoding='utf-8').read()
    for m in MUTANTS:
        assert src.count(m['old']) == 1, (m['name'], src.count(m['old']))
        assert m['old'] != m['new']
    with open('mutants.json', 'w', encoding='utf-8') as fh:
        json.dump(MUTANTS, fh, indent=1, ensure_ascii=False); fh.write('\n')
    print('wrote mutants.json:', len(MUTANTS), 'mutants')
