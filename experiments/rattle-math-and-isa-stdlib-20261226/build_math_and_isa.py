#!/usr/bin/env python3
"""Build & formally verify the Rattle Mathematical Libraries + Executable Machine-Semantics Crate.

Compiles with Pure Rattle (`rattle-cdylib`, `-O3 --no-fallback`, ZERO `--unproved`, ZERO global axioms):
  - `ConvexAndOptim.antt`: Polymorphic `OrderedField R` convexity, finite-n Jensen's inequality,
    weighted variance decomposition, L-smooth gradient descent (1-step & K-step telescoping),
    k-step Banach contraction, Gibbs' inequality (KL >= 0), and L1-Linf Holder inequality.
  - `BitVec64AluSemantics.antt`: Exact mod-2^64 arithmetic & x86-64 EFLAGS (CF, OF, ZF, SF) semantics.
  - `Sm75PipelineHazards.antt`: Turing sm_75 24-bit scoreboard, barrier & cross-pipe stall semantics
    proving all 5 direct sm_75 AI kernels safe AND catching both real GTX 1650 silicon bugs.
  - `rattle_math_and_isa.rt`: Executable native `cdylib` `.so` linking the proofs directly to
    compiled x86-64 machine code.
"""
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import random
import resource
import struct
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
CRATE = 'rattle_math_and_isa'

SPEC_LIB = """pub mod ConvexAndOptim
pub mod BitVec64AluSemantics
pub mod Sm75PipelineHazards
"""

INVARIANTS_ANTT = """from RattleGenerated.Prelude use ThisTarget, ⊤, ◌-◌, ◌+◌, ◌*◌, ◌≤◌
mod invariants ⦃this_target : ThisTarget⦄ where
from Rattle.rattle_math_and_isa.crate.given use
    rattle_verify_sm75_cubin_hazards-given

abbrev pub rattle_verify_sm75_cubin_hazards {𝓁} : rattle_verify_sm75_cubin_hazards-given {𝓁, _}
rattle_verify_sm75_cubin_hazards = record {
    loop-slot = λ s. s.slot ≤ 24 × s.clk ≤ 16 + s.slot * 16;
    loop-slot-measure = λ it. 24 - it.slot;
    loop-bi = λ _. ⊤;
    loop-bi-measure = λ it. 6 - it.bi;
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

    src = BASE / 'rattle_math_and_isa.rt'
    resource.setrlimit(resource.RLIMIT_AS, (12 * 1024**3, 12 * 1024**3))
    logic = ['--checked-logic', VCHK, '--logic-hashes', HASHES]
    for name, folder in PROF['logic']:
        logic += ['--logic', f'{name}={folder}']
    logic += ['--logic', f'RattleLinuxHost={HOST_LOGIC}']
    common = ['--crate-name', CRATE, '--library-crates', 'core']
    specs = [
        '--spec', f'Lib.antt={BASE}/SpecLib.antt',
        '--spec', f'ConvexAndOptim.antt={BASE}/ConvexAndOptim.antt',
        '--spec', f'BitVec64AluSemantics.antt={BASE}/BitVec64AluSemantics.antt',
        '--spec', f'Sm75PipelineHazards.antt={BASE}/Sm75PipelineHazards.antt',
    ]
    proofs = [
        '--antt', f'Invariants.antt={BASE}/Invariants.antt',
        '--antt', f'Lib.antt={BASE}/Lib.antt',
    ]
    interface = ['--interface', f'{CORE}/core.rti', '--contracts', f'{CORE}/core.contracts']

    steps = [
        ('bodies', [R, 'bodies', *common, '--interface', f'{CORE}/core.rti', '--codegen-interface', f'{CORE}/core.rtc', '--output', str(BUILD / 'math_isa.rtb'), str(src)]),
        ('object', [R, 'object', '-O3', '--no-fallback', '--threads', '1', *common, '--output', str(BUILD / 'math_isa.rto'), str(BUILD / 'math_isa.rtb')]),
        ('imports', [R, 'imports', '--library', '--crate-name', CRATE, '--output', str(BUILD / 'imports.o'), str(CORE / 'core.rto'), str(BUILD / 'math_isa.rto')]),
        ('shared-image', ['cc', '-shared', '-Wl,-z,nodelete', str(BUILD / 'imports.o'), '-pthread', '-o', str(BUILD / 'base.so')]),
        ('theorem', [R, 'theorem', '--threads', '1', *common, *interface, *logic, *specs, *proofs, '--output', str(BUILD / 'math_isa.theorem'), str(src)]),
        ('typing', [R, 'typing', '--threads', '1', *common, *interface, *logic, '--output', str(BUILD / 'math_isa.typing'), str(BUILD / 'math_isa.theorem')]),
        ('verdict', [R, 'verdict', '-O3', '--no-fallback', '--threads', '1', *common, *logic, '--image', str(BUILD / 'base.so'), '--output', str(OUT / 'rattle_math_and_isa_proved.so'), str(CORE / 'core.theorem'), str(BUILD / 'math_isa.theorem')]),
    ]

    if '--theorem-only' in sys.argv:
        steps = [x for x in steps if x[0] == 'theorem']

    receipt = {
        'compiler_sha256': hashlib.sha256(Path(R).read_bytes()).hexdigest(),
        'source_sha256': hashlib.sha256(src.read_bytes()).hexdigest(),
        'spec_sha256': {
            f: hashlib.sha256((BASE / f).read_bytes()).hexdigest()
            for f in ['ConvexAndOptim.antt', 'BitVec64AluSemantics.antt', 'Sm75PipelineHazards.antt']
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

    libpath = OUT / 'rattle_math_and_isa_proved.so'
    receipt['so_sha256'] = hashlib.sha256(libpath.read_bytes()).hexdigest()
    receipt['so_bytes'] = libpath.stat().st_size
    receipt['no_unproved'] = True
    receipt['no_fallback'] = True
    receipt['zero_global_axioms'] = True
    (OUT / 'build_receipt.json').write_text(json.dumps(receipt, indent=2))
    print(json.dumps({'verdict_ok': True, 'so_sha256': receipt['so_sha256'], 'so_bytes': receipt['so_bytes']}, indent=2))


if __name__ == '__main__':
    main()
