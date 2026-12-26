#!/usr/bin/env python3
"""Initialize isolated pinned prerequisites; no download, fallback or rental."""
import hashlib,json,os,shutil
from pathlib import Path
B=Path(__file__).resolve().parent
TC=Path(os.environ.get('RATTLE_TOOLCHAIN','/opt/sg-private/rattle-verified-toolchain-20261226'))
assert hashlib.sha256((TC/'rattle-cdylib').read_bytes()).hexdigest()=='e3139e4e16e06c7e297405d232fd7d6b14137e4082320cf549ba79e213cd67ae'
def copy_tree(src,dst):
 shutil.copytree(src,dst,ignore=lambda p,n:[x for x in n if x.endswith('.cache') or x in ['mutants','__pycache__']],dirs_exist_ok=True)
if not (B/'repro/core_checked/core.theorem').exists():copy_tree(TC/'core_fma',B/'repro/core_checked')
if not (B/'repro/ai_kernel_bytes/build/bytes.theorem').exists():
 src=Path(os.environ.get('RATTLE_BYTE_LIBRARY','/opt/sg-private/rattle-ai-kernel-bytes-20261226-v2'))
 for folder in ['src','specs','proofs','build']:copy_tree(src/folder,B/'repro/ai_kernel_bytes'/folder)
(B/'repro/baseline').mkdir(parents=True,exist_ok=True)
for mode in range(4):
 dst=B/'repro/baseline'/f'mode{mode}.cubin'
 if not dst.exists():shutil.copy2(TC/'baseline/out/cubins'/dst.name,dst)
pins=json.loads((B/'prerequisite_pins.json').read_text())
for rel,expected in pins['files'].items():
 actual=hashlib.sha256((B/rel).read_bytes()).hexdigest()
 assert actual==expected,(rel,actual,expected)
print(json.dumps({'checked_prerequisites':len(pins['files']),'passed':True}))
