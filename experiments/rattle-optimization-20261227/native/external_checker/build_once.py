#!/usr/bin/env python3
"""One coordinated, pinned strict checker build, through the existing CPU gate."""
from pathlib import Path
import hashlib,json,subprocess,sys,time
P=Path(__file__).resolve().parent
SRC=P/'candidate_v1/rattle';OUT=P/'build_v1'


def verify():
    records=json.loads((P/'build_inputs.json').read_text())['files']
    for name,record in records.items():
        p=Path(name);assert p.stat().st_size==record['bytes'] and hashlib.sha256(p.read_bytes()).hexdigest()==record['sha256'],name


def main():
    assert not OUT.exists(),'Preserve earlier build outcome; never redispatch under a new identity'
    verify();OUT.mkdir()
    command=['/mnt/geth-vol1/claude-recheck-20261226/gated.sh',str(OUT/'gate.log'),sys.executable,'-B',str(SRC/'build.py'),
             '--crate','cubincheck','--src',str(SRC/'cubincheck.rt'),
             '--antt','Lib.antt='+str(SRC/'Lib.antt'),'--antt','Invariants.antt='+str(SRC/'Invariants.antt'),
             '--spec','Lib.antt='+str(SRC/'specs/Lib.antt'),'--extra',str(SRC/'src/cubincheck.rt.in'),
             '--extra',str(SRC/'gen/gen_tables.py'),'--extra',str(SRC/'gen/gen_invariants.py'),
             '--extra',str(P/'candidate_v1/spec/SPEC.md'),'--extra',str(P/'prepare_extension.py'),
             '--toolchain',str(P/'upstream/pilot/toolchain.local.json'),'--out',str(OUT),'--record',str(OUT),
             '--timeout','600','--tag','gemm-six-forms-v1']
    started=time.time();result=subprocess.run(command);verify()
    receipt={'schema':'isolated-checker-build-wrapper-v1','strict_returncode':result.returncode,
             'inputs_unchanged_before_after':True,'input_manifest_sha256':hashlib.sha256((P/'build_inputs.json').read_bytes()).hexdigest(),
             'started_unix':started,'finished_unix':time.time(),'command':command,'gpu_launches':0}
    if result.returncode==0:
        cc=json.loads((P/'build_inputs.json').read_text())['cc_path']
        driver=subprocess.run([cc,'-O2','-Wall','-Wextra','-o',str(OUT/'driver'),str(SRC/'driver.c'),'-ldl'],capture_output=True,text=True)
        receipt['driver_returncode']=driver.returncode;receipt['driver_stderr']=driver.stderr
        assert driver.returncode==0,driver.stderr
        receipt['driver_sha256']=hashlib.sha256((OUT/'driver').read_bytes()).hexdigest()
        receipt['checker_sha256']=hashlib.sha256((OUT/'cubincheck.so').read_bytes()).hexdigest()
    (P/'build_wrapper_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt),flush=True)
    return result.returncode


if __name__=='__main__':raise SystemExit(main())
