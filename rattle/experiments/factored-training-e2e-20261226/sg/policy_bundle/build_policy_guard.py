"""Build one checked Rattle predicate and exhaust its finite Boolean ABI."""
from pathlib import Path
import ctypes
import hashlib
import json
import os
import subprocess
import time

os.chdir(Path(__file__).resolve().parent)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
home = Path('/var/tmp/rattle-cdylib-verdict-20261225')
compiler = home/'rattle-cdylib'
profile = Path('/mnt/geth-vol1/dot-rattle-standalone-verdict.cXc1kP/profile.json')
logic_root = Path('/var/tmp/rattle-gpu-native-v1-20261225/native_sass_fp32/out')
core = home/'dblock_proved'
host = home/'repo/rattle/logic/linux/host/src'
logic = ['--checked-logic',logic_root/'vchk_fresh','--logic-hashes',logic_root/'verdict.hashes']
for name,folder in json.loads(profile.read_text())['logic']:
    logic += ['--logic',name+'='+folder]
logic += ['--logic',f'RattleLinuxHost={host}']
unit = ['--threads','1','--crate-name','policy_guard','--library-crates','core']
interface = ['--interface',core/'core.rti']
theory = [*unit,*interface,'--contracts',core/'core.contracts',*logic,'--antt','Lib.antt=Lib.antt']
verdict = [compiler,'verdict','-O3','--no-fallback',*unit,*logic]
receipt = {'schema':'sg.rattle.policy-hold.v1','scope':'one pure admission predicate; Python identity, cache, transport and policy classification tested separately',
           'all_verified':False,'commands':[],'mutations':[],'sha256':{p:sha(p) for p in ('policy_guard.rt','Lib.antt','build_policy_guard.py')}}
receipt['sha256'].update({k:sha(v) for k,v in [('compiler',compiler),('core.theorem',core/'core.theorem'),('core.contracts',core/'core.contracts'),('logic_hashes',logic_root/'verdict.hashes')]})
def run(name,cmd,bad=False):
    start=time.monotonic()
    proc=subprocess.run([str(x) for x in cmd],text=True,capture_output=True,timeout=90)
    row={'stage':name,'rc':proc.returncode,'seconds':round(time.monotonic()-start,3)}
    (Path(name.replace(' ','_').replace('/','_')+'.log')).write_text(proc.stdout+proc.stderr)
    print(json.dumps(row),flush=True)
    if bad:
        if proc.returncode != 1 or 'has goals that its tactic' not in proc.stdout+proc.stderr:
            raise RuntimeError('negative proof did not reject as expected: '+(proc.stdout+proc.stderr)[-1500:])
        receipt['mutations'].append(row)
    elif proc.returncode:
        raise RuntimeError('build failed: '+(proc.stdout+proc.stderr)[-2000:])
    else:
        receipt['commands'].append(row)
run('theorem',[compiler,'theorem',*theory,'--output','policy_guard.theorem','policy_guard.rt'])
run('typing',[compiler,'typing',*theory,'--output','policy_guard.typing','policy_guard.theorem'])
run('verdict',[*verdict,'--output','policy_guard.elf',core/'core.theorem','policy_guard.theorem'])
run('execute',['./policy_guard.elf'])
run('bodies',[compiler,'bodies',*unit,*interface,'--codegen-interface',core/'core.rtc','--output','policy_guard.rtb','policy_guard.rt'])
run('object',[compiler,'object','-O3','--no-fallback',*unit,'--output','policy_guard.rto','policy_guard.rtb'])
run('imports',[compiler,'imports','--library','--crate-name','policy_guard','--output','policy_guard.o',core/'core.rto','policy_guard.rto'])
run('shared_base',['cc','-shared','-Wl,-z,nodelete','policy_guard.o','-pthread','-o','base.so'])
run('shared_verdict',[*verdict,'--image','base.so','--output','policy_guard.so',core/'core.theorem','policy_guard.theorem'])
lib=ctypes.CDLL(str(Path('policy_guard.so').resolve()))
fn=lib.policy_hold_admit
fn.argtypes=[ctypes.c_uint8]*8
fn.restype=ctypes.c_uint8
bits=[]
for value in range(256):
    flags=[(value >> (7-i)) & 1 for i in range(8)]
    expected=int(flags == [1,1,1,1,1,0,0,0])
    actual=int(fn(*flags))
    if actual != expected: raise RuntimeError('native/table mismatch')
    bits.append(str(actual))
Path('policy_tables.json').write_text(json.dumps({'policy_hold_admit':''.join(bits)},sort_keys=True)+'\n')
source=Path('policy_guard.rt').read_text()
for name,old,new in [('mutant_anonymous','known_static == 1 && named == 1 &&','known_static == 1 &&'),
                     ('mutant_urgent','&& urgent == 0 && failed == 0','&& failed == 0')]:
    assert source.count(old)==1
    Path(name+'.rt').write_text(source.replace(old,new))
    run(name,[compiler,'theorem',*theory,'--output',name+'.theorem',name+'.rt'],bad=True)
receipt['sha256'].update({p:sha(p) for p in ('policy_guard.theorem','policy_guard.typing','policy_guard.so','policy_tables.json')})
receipt.update(all_verified=True,proved_functions=['policy_hold_admit'],native_boolean_cases=256)
Path('policy_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps({'ok':True,'receipt':'policy_receipt.json','native_boolean_cases':256}),flush=True)
