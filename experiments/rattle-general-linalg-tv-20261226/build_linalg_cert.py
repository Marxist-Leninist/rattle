#!/usr/bin/env python3
"""Build & formally prove the Pure-Rattle `-O3 --no-fallback` General Linear Algebra & Certificate Library.

Stages (ZERO `--unproved`, ZERO `--fallback`, ZERO global axioms):
  1. `bodies` + `object -O3 --no-fallback` + `imports` + `shared-image` (`base.so`)
  2. `theorem` (linking `GeneralLinearAlgebra.antt` + all 10 native `extern "C"` function contracts)
  3. `typing`
  4. `verdict -O3 --no-fallback` -> `out/rattle_linalg_cert_proved.so`
"""
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

BASE = Path(__file__).resolve().parent
BUILD = BASE / 'build'
OUT = BASE / 'out'
BUILD.mkdir(exist_ok=True)
OUT.mkdir(exist_ok=True)

R = os.environ.get('RATTLE_GPU_COMPILER', '/var/tmp/rattle-cdylib-verdict-20261225/rattle-cdylib')
CORE = Path(os.environ.get('RATTLE_GPU_CORE', '/var/tmp/rattle-gpu-full-isa-20261225/core_fma'))
PROF = json.loads(Path(os.environ.get('RATTLE_GPU_PROFILE', '/mnt/geth-vol1/dot-rattle-standalone-verdict.cXc1kP/profile.json')).read_text())
HOST_LOGIC = os.environ.get('RATTLE_GPU_HOST_LOGIC', '/var/tmp/rattle-cdylib-verdict-20261225/repo/rattle/logic/linux/host/src')
VCHK = os.environ.get('RATTLE_GPU_CHECKED_LOGIC', '/var/tmp/rattle-gpu-native-v1-20261225/native_sass_fp32/out/vchk_fresh')
HASHES = os.environ.get('RATTLE_GPU_LOGIC_HASHES', '/var/tmp/rattle-gpu-native-v1-20261225/native_sass_fp32/out/verdict.hashes')
CRATE = 'rattle_linalg_cert'

SPEC_LIB = """pub mod GeneralLinearAlgebra
"""

INVARIANTS_ANTT = """from RattleGenerated.Prelude use ThisTarget, ⊤, pos, ◌-◌, ◌+◌, ◌*◌, ◌≤◌, ◌≤ℤ◌
from RattleIntegers.Integer use negative
mod invariants ⦃this_target : ThisTarget⦄ where
from Rattle.rattle_linalg_cert.crate.given use
    rattle_la_verify_ldlt_psd-given,
    rattle_la_verify_indefinite_witness-given,
    rattle_la_verify_orthog_proj-given

abbrev pub rattle_la_verify_ldlt_psd {𝓁} : rattle_la_verify_ldlt_psd-given {𝓁, _}
rattle_la_verify_ldlt_psd = record {
    loop-i = λ s. s.i ≤ 8;
    loop-i-measure = λ it. 8 - it.i;
    loop-j = λ s. s.j ≤ 8;
    loop-j-measure = λ it. 8 - it.j;
    loop-r = λ s. s.r ≤ 8 × (negative (s.r * 68719476736) ≤ℤ s.acc) × (s.acc ≤ℤ pos (s.r * 68719476736));
    loop-r-measure = λ it. 8 - it.r;
}

abbrev pub rattle_la_verify_indefinite_witness {𝓁} : rattle_la_verify_indefinite_witness-given {𝓁, _}
rattle_la_verify_indefinite_witness = record {
    loop-i = λ s. s.i ≤ 8 × (negative (s.i * 549755813888) ≤ℤ s.q) × (s.q ≤ℤ pos (s.i * 549755813888));
    loop-i-measure = λ it. 8 - it.i;
    loop-j = λ s. s.j ≤ 8 × (negative (s.j * 16777216) ≤ℤ s.row_dot) × (s.row_dot ≤ℤ pos (s.j * 16777216));
    loop-j-measure = λ it. 8 - it.j;
}

abbrev pub rattle_la_verify_orthog_proj {𝓁} : rattle_la_verify_orthog_proj-given {𝓁, _}
rattle_la_verify_orthog_proj = record {
    loop-a = λ s. s.a ≤ 8;
    loop-a-measure = λ it. 8 - it.a;
    loop-b = λ s. s.b ≤ 8;
    loop-b-measure = λ it. 8 - it.b;
    loop-i = λ s. s.i ≤ 8 × (negative (s.i * 4096) ≤ℤ s.d) × (s.d ≤ℤ pos (s.i * 4096));
    loop-i-measure = λ it. 8 - it.i;
    loop-a1 = λ s. s.a1 ≤ 8;
    loop-a1-measure = λ it. 8 - it.a1;
    loop-i1 = λ s. s.i1 ≤ 8 × (negative (s.i1 * 4096) ≤ℤ s.ca) × (s.ca ≤ℤ pos (s.i1 * 4096));
    loop-i1-measure = λ it. 8 - it.i1;
    loop-i2 = λ s. s.i2 ≤ 8
        × (pos 0 ≤ℤ s.p_norm2) × (s.p_norm2 ≤ℤ pos (s.i2 * 281474976710656))
        × (pos 0 ≤ℤ s.r_norm2) × (s.r_norm2 ≤ℤ pos (s.i2 * 1125899906842624))
        × (pos 0 ≤ℤ s.v_norm2) × (s.v_norm2 ≤ℤ pos (s.i2 * 4096));
    loop-i2-measure = λ it. 8 - it.i2;
    loop-a2 = λ s. s.a2 ≤ 8 × (negative (s.a2 * 2097152) ≤ℤ s.pi) × (s.pi ≤ℤ pos (s.a2 * 2097152));
    loop-a2-measure = λ it. 8 - it.a2;
    loop-b2 = λ s. s.b2 ≤ 8;
    loop-b2-measure = λ it. 8 - it.b2;
    loop-i3 = λ s. s.i3 ≤ 8 × (negative (s.i3 * 2147483648) ≤ℤ s.od) × (s.od ≤ℤ pos (s.i3 * 2147483648));
    loop-i3-measure = λ it. 8 - it.i3;
}
"""

LIB_ANTT = """from RattleGenerated.Prelude use ThisTarget
mod proofs ⦃this_target : ThisTarget⦄ where
from native.List use lengths

pub from native.List use lengths as default_tactic
"""


def main():
    (BASE / 'SpecLib.antt').write_text(SPEC_LIB)
    (BASE / 'Invariants.antt').write_text(INVARIANTS_ANTT)
    (BASE / 'Lib.antt').write_text(LIB_ANTT)

    src = BASE / 'rattle_linalg_cert.rt'
    resource.setrlimit(resource.RLIMIT_AS, (12 * 1024**3, 12 * 1024**3))
    logic = ['--checked-logic', VCHK, '--logic-hashes', HASHES]
    for name, folder in PROF['logic']:
        logic += ['--logic', f'{name}={folder}']
    logic += ['--logic', f'RattleLinuxHost={HOST_LOGIC}']
    common = ['--crate-name', CRATE, '--library-crates', 'core']
    specs = [
        '--spec', f'Lib.antt={BASE}/SpecLib.antt',
        '--spec', f'GeneralLinearAlgebra.antt={BASE}/GeneralLinearAlgebra.antt',
    ]
    proofs = [
        '--antt', f'Invariants.antt={BASE}/Invariants.antt',
        '--antt', f'Lib.antt={BASE}/Lib.antt',
    ]
    interface = ['--interface', f'{CORE}/core.rti', '--contracts', f'{CORE}/core.contracts']

    steps = [
        ('bodies', [R, 'bodies', *common, '--interface', f'{CORE}/core.rti', '--codegen-interface', f'{CORE}/core.rtc', '--output', str(BUILD / 'linalg.rtb'), str(src)]),
        ('object', [R, 'object', '-O3', '--no-fallback', '--threads', '1', *common, '--output', str(BUILD / 'linalg.rto'), str(BUILD / 'linalg.rtb')]),
        ('imports', [R, 'imports', '--library', '--crate-name', CRATE, '--output', str(BUILD / 'imports.o'), str(CORE / 'core.rto'), str(BUILD / 'linalg.rto')]),
        ('shared-image', ['cc', '-shared', '-Wl,-z,nodelete', str(BUILD / 'imports.o'), '-pthread', '-o', str(BUILD / 'base.so')]),
        ('theorem', [R, 'theorem', '--threads', '1', *common, *interface, *logic, *specs, *proofs, '--output', str(BUILD / 'linalg.theorem'), str(src)]),
        ('typing', [R, 'typing', '--threads', '1', *common, *interface, *logic, '--output', str(BUILD / 'linalg.typing'), str(BUILD / 'linalg.theorem')]),
        ('verdict', [R, 'verdict', '-O3', '--no-fallback', '--threads', '1', *common, *logic, '--image', str(BUILD / 'base.so'), '--output', str(OUT / 'rattle_linalg_cert_proved.so'), str(CORE / 'core.theorem'), str(BUILD / 'linalg.theorem')]),
    ]

    if '--theorem-only' in sys.argv:
        steps = [x for x in steps if x[0] == 'theorem']

    receipt = {
        'compiler_sha256': hashlib.sha256(Path(R).read_bytes()).hexdigest(),
        'source_sha256': hashlib.sha256(src.read_bytes()).hexdigest(),
        'spec_sha256': {
            'GeneralLinearAlgebra.antt': hashlib.sha256((BASE / 'GeneralLinearAlgebra.antt').read_bytes()).hexdigest(),
        },
        'steps': [],
    }

    for label, command in steps:
        t0 = time.monotonic()
        res = subprocess.run(command, capture_output=True, text=True)
        dt = time.monotonic() - t0
        (BUILD / f'{label}.stdout').write_text(res.stdout)
        (BUILD / f'{label}.stderr').write_text(res.stderr)
        receipt['steps'].append({
            'stage': label,
            'returncode': res.returncode,
            'elapsed_s': round(dt, 3),
            'command': command,
            'stdout_tail': res.stdout[-500:],
            'stderr_tail': res.stderr[-2500:],
        })
        print(f'[{label}] rc={res.returncode} elapsed={dt:.2f}s', flush=True)
        if res.returncode != 0:
            print('STDERR:\n', res.stderr[-4000:], flush=True)
            (OUT / 'build_receipt_failed.json').write_text(json.dumps(receipt, indent=2))
            sys.exit(res.returncode)

    if '--theorem-only' in sys.argv:
        print('THEOREM ONLY PASSED!')
        return

    libpath = OUT / 'rattle_linalg_cert_proved.so'
    receipt['so_sha256'] = hashlib.sha256(libpath.read_bytes()).hexdigest()
    receipt['so_bytes'] = libpath.stat().st_size
    receipt['no_unproved'] = True
    receipt['no_fallback'] = True
    receipt['zero_global_axioms'] = True
    (OUT / 'build_receipt.json').write_text(json.dumps(receipt, indent=2))
    print(json.dumps({'verdict_ok': True, 'so_sha256': receipt['so_sha256'], 'so_bytes': receipt['so_bytes']}, indent=2))


if __name__ == '__main__':
    main()
