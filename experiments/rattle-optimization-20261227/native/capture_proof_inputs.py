#!/usr/bin/env python3
"""Pin the installed proof/compiler inputs, without modifying any dependency."""
import hashlib, json, shutil, subprocess
from pathlib import Path
BASE=Path(__file__).resolve().parent
compiler=Path('/var/tmp/rattle-cdylib-verdict-20261225/rattle-cdylib')
core=Path('/var/tmp/rattle-gpu-full-isa-20261225/core_fma')
profile=Path('/mnt/geth-vol1/dot-rattle-standalone-verdict.cXc1kP/profile.json')
checked=Path('/var/tmp/rattle-gpu-native-v1-20261225/native_sass_fp32/out/vchk_fresh')
hashes=checked.parent/'verdict.hashes'
host=Path('/var/tmp/rattle-cdylib-verdict-20261225/repo/rattle/logic/linux/host/src')
cc=Path(shutil.which('cc')).resolve()
dirs=[checked,host]+[Path(folder) for name,folder in json.loads(profile.read_text())['logic']]
files={compiler,profile,hashes,cc}
files.update(core/name for name in ['core.rti','core.rtc','core.rto','core.theorem','core.contracts'])
for directory in dirs:
    if directory.is_file(): files.add(directory)
    else:
        r=subprocess.run(['rg','--files','--hidden','--no-ignore','--follow',str(directory)],capture_output=True,text=True,check=True)
        files.update(Path(s) for s in r.stdout.splitlines())
records={str(p):{'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in sorted(files) if p.is_file()}
out={'schema':'gemm-opt-proof-input-manifest-v1','files':records,'compiler_checkout_revision':subprocess.check_output(['git','-C','/var/tmp/rattle-cdylib-verdict-20261225/repo','rev-parse','HEAD'],text=True).strip(),'cc_version':subprocess.check_output([str(cc),'--version'],text=True),'proof_scope':'Rattle scalar contracts, emitter bounds/lengths, and declared AnTT mathematical lemmas; not a complete NVIDIA device semantics proof.'}
path=BASE/'proof_inputs.json'
path.write_text(json.dumps(out,sort_keys=True,indent=2)+'\n')
print(json.dumps({'manifest_bytes':path.stat().st_size,'manifest_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'input_files':len(records),'cc_path':str(cc),'cc_sha256':records[str(cc)]['sha256'],'compiler_checkout_revision':out['compiler_checkout_revision']}))
