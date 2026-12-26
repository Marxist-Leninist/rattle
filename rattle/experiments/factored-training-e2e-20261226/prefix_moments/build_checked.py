#!/usr/bin/env python3
"""Build the array-to-list prefix bridge with exact exported contract provenance."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import time

ROOT = Path(__file__).resolve().parent
TC = Path(os.environ.get('RATTLE_VERIFIED_TOOLCHAIN', '/opt/sg-private/rattle-verified-toolchain-20261226'))
MOMENTS = Path(os.environ.get('RATTLE_MOMENTS_LOGIC', str(ROOT/'inputs/antt/finite-moments/src')))
COMPILER_SHA = 'e3139e4e16e06c7e297405d232fd7d6b14137e4082320cf549ba79e213cd67ae'

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--source', type=Path, default=ROOT/'src/lib.rt')
    p.add_argument('--build-dir', type=Path, default=ROOT/'build')
    p.add_argument('--stop-after', choices=['contracts','theorem','typing','verdict'], default='verdict')
    p.add_argument('--theorem-only', action='store_true')
    p.add_argument('--cpu', type=int, default=14)
    a = p.parse_args()
    os.sched_setaffinity(0, {a.cpu})
    resource.setrlimit(resource.RLIMIT_AS, (12*1024**3, 12*1024**3))
    resource.setrlimit(resource.RLIMIT_CPU, (600,600))
    os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    b = a.build_dir.resolve()
    b.mkdir(parents=True, exist_ok=True)
    r = str(TC/'rattle-cdylib')
    assert sha(r) == COMPILER_SHA, 'Compiler pin mismatch'
    core = TC/'core_fma'
    profile = json.loads((TC/'logic_profile.json').read_text())
    logic = ['--checked-logic', str(TC/'checked_logic'), '--logic-hashes', str(TC/'verdict.hashes')]
    for name, folder in profile['logic']:
        logic += ['--logic', f'{name}={folder}']
    logic += ['--logic', f'RattleLinuxHost={TC}/host_logic']
    common = ['--crate-name','prefix_moments','--library-crates','core']
    interfaces = ['--interface',str(core/'core.rti'),'--contracts',str(core/'core.contracts')]
    specs = ['--antt',f'Lib.antt={ROOT}/specs/Lib.antt','--antt',f'Moments.antt={MOMENTS}/Lib.antt','--antt',f'Prefix.antt={ROOT}/specs/Prefix.antt']
    proofs = ['--antt',f'Lib.antt={ROOT}/proofs/Lib.antt','--antt',f'Invariants.antt={ROOT}/proofs/Invariants.antt']
    contracts = ROOT/'build/prefix_moments.contracts' if a.theorem_only else b/'prefix_moments.contracts'
    steps = [
        ('interface',[r,'interface',*common,'--interface',str(core/'core.rti'),'--output',str(b/'prefix_moments.rti'),str(a.source)]),
        ('codegen-interface',[r,'codegen-interface',*common,'--interface',str(core/'core.rti'),'--codegen-interface',str(core/'core.rtc'),'--output',str(b/'prefix_moments.rtc'),str(a.source)]),
        ('contracts',[r,'contracts','--threads','1',*common,*interfaces,*logic,*specs,'--output',str(b/'prefix_moments.contracts'),str(a.source)]),
        ('theorem',[r,'theorem','--threads','1',*common,*interfaces,'--contracts',str(contracts),*logic,*proofs,'--output',str(b/'prefix.theorem'),str(a.source)]),
        ('typing',[r,'typing','--threads','1',*common,*interfaces,*logic,'--output',str(b/'prefix.typing'),str(b/'prefix.theorem')]),
        ('bodies',[r,'bodies',*common,'--interface',str(core/'core.rti'),'--codegen-interface',str(core/'core.rtc'),'--output',str(b/'prefix.rtb'),str(a.source)]),
        ('export',[r,'export',*common,'--output',str(b/'prefix_moments.rte'),str(b/'prefix.rtb')]),
        ('object',[r,'object','-O3','--no-fallback','--threads','1',*common,'--output',str(b/'prefix.rto'),str(b/'prefix.rtb')]),
        ('imports',[r,'imports','--library','--crate-name','prefix_moments','--output',str(b/'imports.o'),str(core/'core.rto'),str(b/'prefix.rto')]),
        ('shared-image',['cc','-shared','-Wl,-z,nodelete',str(b/'imports.o'),'-pthread','-o',str(b/'base.so')]),
        ('verdict',[r,'verdict','-O3','--no-fallback','--threads','1',*common,*logic,'--image',str(b/'base.so'),'--output',str(b/'libprefix_moments.so'),str(core/'core.theorem'),str(b/'prefix.theorem')]),
    ]
    if a.theorem_only:
        steps = [x for x in steps if x[0]=='theorem']
    receipt = {'compiler_sha256':sha(r),'source_sha256':sha(a.source),
               'spec_sha256':sha(ROOT/'specs/Prefix.antt'),
               'proof_sha256':{x.name:sha(x) for x in (ROOT/'proofs').glob('*.antt')},
               'moments_source_sha256':sha(MOMENTS/'Lib.antt'),
               'logic_manifest_sha256':sha(TC/'verdict.hashes'),
               'cpu_affinity':sorted(os.sched_getaffinity(0)),
               'address_space_cap_bytes':12*1024**3,'no_unproved':True,
               'no_fallback':True,'new_axioms':False,'steps':[]}
    for name, command in steps:
        start = time.monotonic()
        result = subprocess.run(command,text=True,capture_output=True,timeout=600)
        (b/(name+'.stdout')).write_text(result.stdout)
        (b/(name+'.stderr')).write_text(result.stderr)
        row = {'stage':name,'command':command,'returncode':result.returncode,'elapsed_s':time.monotonic()-start}
        receipt['steps'].append(row)
        (b/'build_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
        print(f'{name}: rc={result.returncode}, seconds={row["elapsed_s"]:.3f}',flush=True)
        if result.returncode:
            print(result.stdout[-10000:]+result.stderr[-14000:],flush=True)
            raise SystemExit(result.returncode)
        if name==a.stop_after:
            break
    receipt['all_requested_stages_passed']=True
    if (b/'libprefix_moments.so').exists():
        receipt['shared_library_sha256']=sha(b/'libprefix_moments.so')
    (b/'build_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')

if __name__=='__main__':
    main()
