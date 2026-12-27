#!/usr/bin/env python3
"""Read-only pinning of the isolated checker, actual toolchain and proof inputs."""
import hashlib,json,shutil,subprocess
from pathlib import Path
P=Path(__file__).resolve().parent
OUT=P/'candidate_v1'
site=json.loads((P/'upstream/pilot/toolchain.local.json').read_text())
compiler_root=Path(site['home']);profile=Path(site['profile']);logic_root=Path(site['logic_root'])
cc=Path(shutil.which('cc')).resolve()
files={compiler_root/'rattle-cdylib',profile,logic_root/'verdict.hashes',cc,
       Path('/mnt/geth-vol1/claude-recheck-20261226/gated.sh'),P/'upstream/pilot/toolchain.local.json',
       P/'prepare_extension.py',P/'build_once.py'}
files.update(compiler_root/'dblock_proved'/n for n in ('core.rti','core.rtc','core.rto','core.theorem','core.contracts'))
dirs=[OUT,logic_root/'vchk_fresh',compiler_root/'repo/rattle/logic/linux/host/src']
dirs += [Path(folder) for name,folder in json.loads(profile.read_text())['logic']]
for directory in dirs:
    if directory.is_file():files.add(directory)
    else:
        result=subprocess.run(['rg','--files','--hidden','--no-ignore','--follow',str(directory)],capture_output=True,text=True,check=True)
        files.update(Path(s) for s in result.stdout.splitlines() if '__pycache__' not in Path(s).parts)
records={str(p):{'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in sorted(files) if p.is_file()}
manifest={'schema':'isolated-checker-input-manifest-v1','files':records,
          'compiler_revision':subprocess.check_output(['git','-C',str(compiler_root/'repo'),'rev-parse','HEAD'],text=True).strip(),
          'cc_path':str(cc),'cc_version':subprocess.check_output([str(cc),'--version'],text=True)}
path=P/'build_inputs.json';assert not path.exists(),'Fresh build input identity required'
path.write_text(json.dumps(manifest,sort_keys=True,indent=2)+'\n')
print(json.dumps({'bytes':path.stat().st_size,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'input_files':len(records),'cc_path':str(cc),'cc_sha256':records[str(cc)]['sha256']}))
