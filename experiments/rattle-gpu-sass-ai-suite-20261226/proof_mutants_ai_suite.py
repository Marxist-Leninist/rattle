#!/usr/bin/env python3
"""Negative proof-soundness mutant suite for all 5 new Direct sm_75 SASS AI Kernels.

Mutates one concrete 128-bit Turing SASS word in each of the 5 new kernels (plus
one prologue bounds-guard mutant) and verifies that `rattle theorem` REJECTS
100% of mutants (rc != 0, no `.theorem` artifact emitted).
"""
import concurrent.futures
import hashlib
import json
import subprocess
import tempfile
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent
RECEIPT = json.loads((BASE / 'out/build_receipt.json').read_text())
CMD = next(r['command'] for r in RECEIPT['steps'] if r['stage'] == 'theorem')
SRC = BASE / 'rattle_gpu_ai_suite.rt'
ORIG = SRC.read_text()

MUTANTS = [
    (
        'gelu_tanh_ex2_to_lg2',
        'imm_word(0x7308, 0, 0, 0),            top_word(0x000e24, 0x0000000800),\n'
        '        imm_word(0x7221, 0, 0, 8),            top_word(0x001fcc, 0x0000000000),\n'
        '        imm_word(0x7308, 9, 0, 0),            top_word(0x000e24, 0x0000001000),',
        'imm_word(0x7308, 0, 0, 0),            top_word(0x000e24, 0x0000000c00),\n'
        '        imm_word(0x7221, 0, 0, 8),            top_word(0x001fcc, 0x0000000000),\n'
        '        imm_word(0x7308, 9, 0, 0),            top_word(0x000e24, 0x0000001000),',
    ),
    (
        'silu_bwd_drop_neg1_on_one_minus_s',
        'const_word(0x7621, 0, 8, 0x17c), top_word(0x001fc8, 0x0000000100),',
        'const_word(0x7621, 0, 8, 0x17c), top_word(0x001fc8, 0x0000000000),',
    ),
    (
        'softcap_tanh_drop_neg2_on_minus_one',
        'fadd_neg_word(0x7221, 0, 0, 8, 1),    top_word(0x000fc8, 0x0000000000),',
        'fadd_neg_word(0x7221, 0, 0, 8, 0),    top_word(0x000fc8, 0x0000000000),',
    ),
    (
        'softplus_lg2_to_rcp',
        'imm_word(0x7308, 0, 0, 0),            top_word(0x000e24, 0x0000000c00),\n'
        '        const_word(0x7a23, 9, 0, 0x17c),      top_word(0x001fd0, 0x0000000005))',
        'imm_word(0x7308, 0, 0, 0),            top_word(0x000e24, 0x0000001000),\n'
        '        const_word(0x7a23, 9, 0, 0x17c),      top_word(0x001fd0, 0x0000000005))',
    ),
    (
        'kl_div_add_instead_of_sub',
        'fadd_neg_word(0x7221, 0, 0, 8, 1),  top_word(0x003fc8, 0x0000000000),',
        'fadd_neg_word(0x7221, 0, 0, 8, 0),  top_word(0x003fc8, 0x0000000000),',
    ),
    (
        'prologue_oob_guard_removed_to_nop',
        'imm_word(0x094d, 0, 0, 0),        top_word(0x000fea, 0x0003800000))',
        'imm_word(0x7918, 0, 0, 0),        top_word(0x000fc0, 0x0000000000))',
    ),
]


def run_one(item):
    name, old, new = item
    cnt = ORIG.count(old)
    assert cnt == 1, f'Mutant {name}: expected 1 occurrence, got {cnt}'
    folder = Path(tempfile.mkdtemp(prefix=name + '-', dir=BASE / 'mutants'))
    changed = folder / 'mutant.rt'
    changed.write_text(ORIG.replace(old, new, 1))
    out = folder / 'mutant.theorem'
    cmd = [
        str(changed) if x == str(SRC) else
        str(out) if x == str(BASE / 'build/ai_suite.theorem') else x
        for x in CMD
    ]
    t0 = time.monotonic()
    p = subprocess.run(cmd, capture_output=True, text=True)
    dt = time.monotonic() - t0
    (folder / 'stderr.txt').write_text(p.stderr)
    (folder / 'stdout.txt').write_text(p.stdout)
    ok = (p.returncode != 0) and (not out.exists())
    first_err = next((ln for ln in p.stderr.splitlines() if 'error:' in ln), '')
    res = {
        'name': name,
        'returncode': p.returncode,
        'theorem_emitted': out.exists(),
        'rejected': ok,
        'elapsed_s': round(dt, 3),
        'first_error': first_err,
        'mutant_source_sha256': hashlib.sha256(changed.read_bytes()).hexdigest(),
    }
    print(json.dumps(res), flush=True)
    return res


def main():
    (BASE / 'mutants').mkdir(exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        results = list(ex.map(run_one, MUTANTS))
    summary = {
        'all_rejected': all(r['rejected'] for r in results),
        'rejected_count': sum(1 for r in results if r['rejected']),
        'total_count': len(results),
        'mutants': results,
    }
    (BASE / 'out/proof_mutants.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps({'all_rejected': summary['all_rejected'],
                      'rejected_count': summary['rejected_count'],
                      'total_count': summary['total_count']}, indent=2))
    assert summary['all_rejected'], 'Some mutant was NOT rejected!'


if __name__ == '__main__':
    main()
