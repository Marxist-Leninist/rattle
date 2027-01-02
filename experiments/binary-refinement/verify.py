# SPDX-License-Identifier: Apache-2.0
"""Prove and run the policy against a pre-verified Rattle cdylib toolchain."""
from pathlib import Path
import hashlib,os,json,subprocess as sp,ctypes,random
if not __debug__: raise RuntimeError('Run with assertions enabled')
base=Path(__file__).resolve().parent
tc=Path(os.environ['RATTLE_TOOLCHAIN']).resolve()
src=base/'src/lib.rt'
core=tc/'core_fma'
rattle=tc/'rattle-cdylib'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run(*cmd,check=True):
    p=sp.run(cmd,cwd=out,text=True,capture_output=True,timeout=190)
    if check and p.returncode:print(p.stdout[-300:],p.stderr[:1900],flush=True);raise RuntimeError(str(cmd[1])+' failed')
    return p
out=base/'build';out.mkdir(exist_ok=True)
common=['--crate-name','scagi_math']
iface=['--interface',core/'core.rti','--contracts',core/'core.contracts']
logic=['--checked-logic',tc/'checked_logic','--logic-hashes',tc/'verdict.hashes']
for n,f in json.loads((tc/'logic_profile.json').read_bytes())['logic']:logic+=['--logic',n+'='+f]
logic+=['--logic','RattleLinuxHost='+str(tc/'host_logic')]
def prove(source,output,check=True):
    return run(rattle,'theorem','--threads','1',*common,*iface,*logic,'--spec','Lib.antt='+str(base/'specs/Lib.antt'),'--antt','Invariants.antt='+str(base/'proofs/Invariants.antt'),'--antt','Lib.antt='+str(base/'proofs/Lib.antt'),'--output',output,source,check=check)
prove(src,'policy.theorem')
print('Theorem accepted',flush=True)
run(rattle,'typing','--threads','1',*common,*iface,*logic,'--output','policy.typing','policy.theorem')
run(rattle,'bodies',*common,'--interface',core/'core.rti','--codegen-interface',core/'core.rtc','--output','policy.rtb',src)
run(rattle,'object','-O3','--no-fallback',*common,'--output','policy.rto','policy.rtb')
run(rattle,'imports','--library',*common,'--output','policy.o',core/'core.rto','policy.rto')
run('cc','-shared','-Wl,-z,nodelete','policy.o','-pthread','-o','policy.so')
run(rattle,'verdict','-O3','--no-fallback','--threads','1',*common,*logic,'--image','policy.so','--output','libpolicy.so',core/'core.theorem','policy.theorem')
print('verdict ok',flush=True)
verdict=(out/'libpolicy.so.axioms').read_text()
decl=[s for s in verdict.splitlines() if s and not s.startswith(' ')]
assert len(decl)==9 and sum(s.startswith('export scagi_math::')for s in decl)==5
assert all(s.startswith(('this verdict is conditional:', 'proved C-ABI exports (unconditional safe Rattle bodies;', 'export scagi_math::','Each also says','No theorem covers the executable.')) for s in decl)
from native_tests import check as native_check
tests=native_check(out/'libpolicy.so')
print(tests,flush=True)
controls=[]
mutants=[('2 * s + 256 * n - t - 256 * p', '2 * s + 256 * n - t - 255 * p'),
         ('560 + 40 * pass + j\n}', '560 + 39 * pass + j\n}'),
         ('return packed * 3;', 'return packed * 2;'),
         ('if negative + gap + 512 < positive', 'if negative + gap + 511 < positive'),
         ('while k < 1024 {', 'while k < 1025 {')]
for i,(before,after) in enumerate(mutants):
    p=out/f'mut{i}.rt'
    code=src.read_text()
    assert code.count(before)==1
    p.write_text(code.replace(before,after))
    z=prove(p,f'mut{i}.theorem',False)
    (out/f'mut{i}.log').write_text(z.stderr)
    assert z.returncode and any(x in z.stderr.lower() for x in ('goal','unproved')), z.stderr[:400]
    controls.append(dict(change=before.strip(),replacement=after.strip(),rc=z.returncode))
record=dict(source=sha(src),compiler=sha(rattle),library=sha(out/'libpolicy.so'),theorem=sha(out/'policy.theorem'),proof=sha(base/'proofs/Lib.antt'),foreign_interface='ABI, pointer validity, backend, libc and link remain trusted',global_axioms=[],goals=sum(' known = omega' in line for line in (base/'proofs/Lib.antt').read_text().splitlines()),negative_controls=controls,tests=tests)
(out/'report.json').write_text(json.dumps(record,indent=2))
print(json.dumps(record))
