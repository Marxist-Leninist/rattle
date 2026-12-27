#!/usr/bin/env python3
"""One strict build; refuse changed pinned dependencies before and after."""
import hashlib, json, subprocess, sys
from pathlib import Path
BASE=Path(__file__).resolve().parent
manifest=json.loads((BASE/'proof_inputs.json').read_text())
def verify():
    for name,record in manifest['files'].items():
        p=Path(name)
        assert p.stat().st_size==record['bytes'] and hashlib.sha256(p.read_bytes()).hexdigest()==record['sha256'], 'changed proof input: '+name
verify()
r=subprocess.run([sys.executable,str(BASE/'build_gemm_native.py')],cwd=BASE)
verify()
print(json.dumps({'schema':'gemm-opt-strict-input-recheck-v1','input_files':len(manifest['files']),'before_and_after_inputs_unchanged':True,'build_returncode':r.returncode}),flush=True)
raise SystemExit(r.returncode)
