#!/usr/bin/env python3
"""Checked build using the retained qualified compiler; never falls back.

All new sources and proof obligations are checked. The existing qualified
logical dependency cache remains pinned by its retained verdict hash manifest.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import time

ROOT = Path(__file__).resolve().parent
TOOLCHAIN = Path(os.environ.get('RATTLE_VERIFIED_TOOLCHAIN', '/opt/sg-private/rattle-verified-toolchain-20261226'))
COMPILER_SHA = 'e3139e4e16e06c7e297405d232fd7d6b14137e4082320cf549ba79e213cd67ae'

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--theorem-only', action='store_true')
    ap.add_argument('--proof-refresh', action='store_true', help='Recheck proofs/verdict against exact existing exported contracts')
    ap.add_argument('--source', type=Path, default=ROOT/'src/lib.rt')
    ap.add_argument('--build-dir', type=Path, default=ROOT/'build')
    ap.add_argument('--cpu', type=int, default=14)
    args = ap.parse_args()
    os.sched_setaffinity(0, {args.cpu})
    # O3 reserves over 9 GiB of sparse virtual tables; physical usage is smaller.
    resource.setrlimit(resource.RLIMIT_AS, (12*1024**3, 12*1024**3))
    resource.setrlimit(resource.RLIMIT_CPU, (600, 600))
    os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    build = args.build_dir.resolve()
    build.mkdir(parents=True, exist_ok=True)
    previous = None
    if args.proof_refresh:
        previous = json.loads((build/'build_receipt.json').read_text())
        assert previous.get('all_requested_stages_passed')
        assert previous['source_sha256'] == sha(args.source)
        assert previous['spec_sha256'] == sha(ROOT/'specs/InstructionBytes.antt')
        assert previous['proof_sha256'] == sha(ROOT/'proofs/Lib.antt')
        (build/'build_receipt.pre_import_fix.json').write_text(json.dumps(previous,indent=2)+'\n')
    r = str(TOOLCHAIN/'rattle-cdylib')
    if sha(r) != COMPILER_SHA:
        raise RuntimeError('Qualified compiler hash mismatch')
    core = TOOLCHAIN/'core_fma'
    profile = json.loads((TOOLCHAIN/'logic_profile.json').read_text())
    logic = ['--checked-logic', str(TOOLCHAIN/'checked_logic'), '--logic-hashes', str(TOOLCHAIN/'verdict.hashes')]
    for name, folder in profile['logic']:
        logic += ['--logic', f'{name}={folder}']
    logic += ['--logic', f'RattleLinuxHost={TOOLCHAIN}/host_logic']
    common = ['--crate-name', 'ai_kernel_bytes', '--library-crates', 'core']
    specs = ['--spec', f'Lib.antt={ROOT}/specs/Lib.antt', '--spec', f'InstructionBytes.antt={ROOT}/specs/InstructionBytes.antt']
    contract_specs = ['--antt' if item == '--spec' else item for item in specs]
    proofs = ['--antt', f'Lib.antt={ROOT}/proofs/Lib.antt']
    interface = ['--interface', str(core/'core.rti'), '--contracts', str(core/'core.contracts')]
    # The theorem must attest the exact exported contract record that callers read.
    own_contracts = ROOT/'build/ai_kernel_bytes.contracts' if args.theorem_only else build/'ai_kernel_bytes.contracts'
    steps = [
        ('interface', [r, 'interface', *common, '--interface', str(core/'core.rti'), '--output', str(build/'ai_kernel_bytes.rti'), str(args.source)]),
        ('codegen-interface', [r, 'codegen-interface', *common, '--interface', str(core/'core.rti'), '--codegen-interface', str(core/'core.rtc'), '--output', str(build/'ai_kernel_bytes.rtc'), str(args.source)]),
        ('contracts', [r, 'contracts', '--threads', '1', *common, *interface, *logic, *contract_specs, '--output', str(build/'ai_kernel_bytes.contracts'), str(args.source)]),
        ('theorem', [r, 'theorem', '--threads', '1', *common, *interface, '--contracts', str(own_contracts), *logic, *proofs, '--output', str(build/'bytes.theorem'), str(args.source)]),
        ('typing', [r, 'typing', '--threads', '1', *common, *interface, *logic, '--output', str(build/'bytes.typing'), str(build/'bytes.theorem')]),
        ('bodies', [r, 'bodies', *common, '--interface', str(core/'core.rti'), '--codegen-interface', str(core/'core.rtc'), '--output', str(build/'bytes.rtb'), str(args.source)]),
        ('export', [r, 'export', *common, '--output', str(build/'ai_kernel_bytes.rte'), str(build/'bytes.rtb')]),
        ('object', [r, 'object', '-O3', '--no-fallback', '--threads', '1', *common, '--output', str(build/'bytes.rto'), str(build/'bytes.rtb')]),
        ('imports', [r, 'imports', '--library', '--crate-name', 'ai_kernel_bytes', '--output', str(build/'imports.o'), str(core/'core.rto'), str(build/'bytes.rto')]),
        ('shared-image', ['cc', '-shared', '-Wl,-z,nodelete', str(build/'imports.o'), '-pthread', '-o', str(build/'base.so')]),
        ('verdict', [r, 'verdict', '-O3', '--no-fallback', '--threads', '1', *common, *logic, '--image', str(build/'base.so'), '--output', str(build/'libai_kernel_bytes.so'), str(core/'core.theorem'), str(build/'bytes.theorem')]),
    ]
    receipt = {
        'compiler_sha256': sha(r), 'source_sha256': sha(args.source),
        'spec_sha256': sha(ROOT/'specs/InstructionBytes.antt'),
        'proof_sha256': sha(ROOT/'proofs/Lib.antt'),
        'logic_manifest_sha256': sha(TOOLCHAIN/'verdict.hashes'),
        'cpu_affinity': sorted(os.sched_getaffinity(0)), 'address_space_cap_bytes': 12*1024**3,
        'no_unproved': True, 'no_fallback': True, 'new_axioms': False,
        'steps': [],
    }
    if args.theorem_only:
        steps = [step for step in steps if step[0] == 'theorem']
    if args.proof_refresh:
        assert not args.theorem_only
        steps = [step for step in steps if step[0] in {'theorem','typing','verdict'}]
        receipt['steps'] = previous['steps']
        receipt['supersedes_receipt_sha256'] = sha(build/'build_receipt.pre_import_fix.json')
        receipt['unaffected_native_stages_reused'] = True
        receipt['exported_contracts_sha256'] = sha(own_contracts)
    for name, command in steps:
        started = time.monotonic()
        result = subprocess.run(command, text=True, capture_output=True, timeout=600)
        (build/(name+'.stdout')).write_text(result.stdout)
        (build/(name+'.stderr')).write_text(result.stderr)
        row = {'stage': name, 'command': command, 'returncode': result.returncode, 'elapsed_s': time.monotonic()-started}
        if previous:
            receipt['steps'] = [row if old['stage']==name else old for old in receipt['steps']]
        else:
            receipt['steps'].append(row)
        (build/'build_receipt.json').write_text(json.dumps(receipt, indent=2)+'\n')
        print(f'{name}: rc={result.returncode}, seconds={row["elapsed_s"]:.3f}', flush=True)
        if result.returncode:
            print(result.stdout[-6000:]+result.stderr[-12000:], flush=True)
            raise SystemExit(result.returncode)
    receipt['all_requested_stages_passed'] = True
    if not args.theorem_only:
        receipt['shared_library_sha256'] = sha(build/'libai_kernel_bytes.so')
    (build/'build_receipt.json').write_text(json.dumps(receipt, indent=2)+'\n')

if __name__ == '__main__':
    main()
