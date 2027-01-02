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
common=['--crate-name','qkv_policy']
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
verdict=(out/'libpolicy.so.axioms').read_text()
declarations=[ln for ln in verdict.splitlines() if ln and not ln.startswith(' ')]
assert len(declarations)==8 and sum(ln.startswith('export qkv_policy::')for ln in declarations)==4
assert all(ln.startswith(('this verdict is conditional:', 'proved C-ABI exports (unconditional safe Rattle bodies;', 'export qkv_policy::','Each also says','No theorem covers the executable.')) for ln in declarations)
print('Native typing and verdict accepted',flush=True)
dll=ctypes.CDLL(str(out/'libpolicy.so'))
def fn(n,a):
    f=getattr(dll,n);f.argtypes=[ctypes.c_uint64]*a;f.restype=ctypes.c_uint64;return f
pick=fn('qkv_pick',7);addr=fn('qkv_offset',3);mem=fn('qkv_packed_bytes',2);ops=fn('qkv_backward_flops',1)
rng=random.Random(30045)
for i in range(2049):
    assert ops(i)==12*1024**2*i
    for live in (1,2,12,24,48,72):assert mem(i,live)==(live+1)*3*1024**2*4+i*3*1024*4
    if i<2048:
        for g in range(3):
            for lane in [0,1023,rng.randrange(1024)]:assert addr(i,g,lane)==(3*i+g)*1024+lane
assert addr(2048,0,0)==addr(0,3,0)==addr(0,0,1024)==6291456
assert not mem(2049,1)and not mem(1,0)and not mem(1,73)and not ops(2049)
good=(1024,12,176160768,100,98,9,1)
assert pick(*good)==1
cases=0
for j,opts in enumerate([[0,1,1024,2048,2049],[0,1,12,72,73,2**64-1],[0,176160767,176160768,943718400,2**64-1],[0,1,100,10**9,10**9+1],[0,97,98,99,10**9,10**9+1],[0,8,9,10],[0,1,2]]):
    for v in opts:
        a=list(good);a[j]=v
        s,l,b,o,n,p,k=a
        expected=1<=s<=2048 and 1<=l<=72 and b>=12582912*(l+1)+s*12288 and 0<o<=10**9 and 0<n<=10**9 and p>=9 and k==1 and 100*n<=98*o
        assert pick(*a)==expected
        cases+=1
mut=[('row * 3072 + group * 1024 + lane\n}', 'row * 3072 + group * 1023 + lane\n}'),('12582912 * live + 12582912 + 12288 * rows\n}', '12582912 * live + 12582912 + 8192 * rows\n}'),('pairs < 9','pairs < 8'),('100 * new_hi > 98 * old_lo','100 * new_hi > 99 * old_lo'),('if valid != 1','if valid > 1')]
controls=[]
for i,(a,b)in enumerate(mut):
    path=out/f'mut{i}.rt'
    code=src.read_text()
    assert code.count(a)==1
    path.write_text(code.replace(a,b))
    p=prove(path,f'mut{i}.theorem',False)
    assert p.returncode!=0 and ('goal' in p.stderr.lower()or 'unproved' in p.stderr.lower()),p.stderr[:500]
    (out/f'mut{i}.log').write_text(p.stderr)
    controls.append(dict(change=a.strip(),replaced_by=b.strip(),rc=p.returncode))
record=dict(source=sha(src),compiler=sha(rattle),library=sha(out/'libpolicy.so'),theorem=sha(out/'policy.theorem'),proof=sha(base/'proofs/Lib.antt'),foreign_interface='C-ABI, compiler and link trusted per emitted verdict',global_axioms=[],negative_controls=controls,decision_tests=cases,layout_tests=2048*9,resource_tests=14343)
(out/'report.json').write_text(json.dumps(record,indent=2))
print(json.dumps(record))
