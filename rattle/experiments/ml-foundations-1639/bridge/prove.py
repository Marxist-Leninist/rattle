# SPDX-License-Identifier: Apache-2.0
"""Recheck the two source contracts actually imported by exports.rt."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    sys.dont_write_bytecode=True
    root=Path(__file__).resolve().parent.parent
    compiler=Path(os.environ['RATTLE_BIN']).resolve(strict=True)
    base=Path(os.environ['RATTLE_CORE_CACHE']).resolve(strict=True)
    src=Path(os.environ['RATTLE_PROOF_SOURCE']).resolve(strict=True)
    default=root.parents[1]/'library/child_process/verification/rattle_lifecycle/verify.py'
    path=Path(os.environ.get('RATTLE_PROOF_HELPER',default)).resolve(strict=True)
    spec=importlib.util.spec_from_file_location('proof_tools',path)
    tools=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tools)
    core=base/'core'
    receipt={'compiler':digest(compiler),'native_ffi_proved':False,'checks':{}}
    for mod,folder,contract in [('bf16_bridge','bf16','round_increment'),
                                ('snapshot_range','sealed-snapshot/model','range_admit')]:
        rt=root/folder/(mod+'.rt')
        antt=rt.with_suffix('.antt')
        with tempfile.TemporaryDirectory() as d:
            work=Path(d)
            args=['--crate-name',mod,'--library-crates','core','--threads','1',
                  '--checked-logic',str(base/'checked_logic'),'--interface',str(core/'core.rti'),
                  '--codegen-interface',str(core/'core.rtc'),'--contracts',str(core/'core.contracts'),
                  *tools.make_logic(src,work)]
            theorem,typing=work/(mod+'.theorem'),work/(mod+'.typing')
            for mode,output,extra in [('theorem',theorem,['--antt','Lib.antt='+str(antt),str(rt)]),
                                      ('typing',typing,[str(theorem)])]:
                subprocess.run([str(compiler),mode,*args,'--output',str(output),*extra],
                               stdout=sys.stderr,cwd=work,check=True,timeout=180)
                if output.stat().st_size==0:
                    raise RuntimeError('empty '+mode+' output')
            receipt['checks'][contract]={p.name:digest(p) for p in [rt,antt,theorem,typing]}
    print(json.dumps(receipt,indent=2,sort_keys=True))

if __name__=='__main__':
    main()
