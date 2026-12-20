#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""One method index over seven explicitly enumerated suites."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from ledger import digest, require

ROOT=Path(__file__).resolve().parent.parent
SUITES=("core/test_verify.py","native_c/test_machine.py","c_lifecycle/test_source_pin.py",
        "rattle_lifecycle/test_verify_provenance.py","test_build_provenance.py",
        "accounting/test_accounting.py","libc/test_check.py")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("ledger","elf","libc-inputs","solver","out"):
        p.add_argument("--"+name,required=True,type=Path)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE="1",Z3=str(a.solver.resolve(strict=True)),
             MONITOR=str(a.elf.resolve(strict=True)),LEDGER=str(a.ledger.resolve(strict=True)),
             LIBC_PROOF_INPUTS=str(a.libc_inputs.resolve(strict=True)))
    def fingerprint():
        return {**{n:digest(ROOT/n) for n in SUITES},**{n:digest(env[n]) for n in ("Z3","MONITOR","LEDGER")}}
    bound=fingerprint()
    rows=[]
    for suite in SUITES:
        script=ROOT/suite
        cmd=[sys.executable,"-B",script]
        if suite=="native_c/test_machine.py":
            cmd.append(env["MONITOR"])
        if suite=="libc/test_check.py":
            cmd=[sys.executable,"-B","-m","unittest","-v","test_check"]
        run=subprocess.run(cmd,cwd=script.parent,env=env,capture_output=True,timeout=240)
        log=a.out/(suite.replace("/","-")+".log")
        log.write_bytes(run.stdout+run.stderr)
        text=log.read_text()
        matches=re.findall(r"(?m)^Ran (\d+) tests? in ",text)
        require(run.returncode==0 and len(matches)==1 and int(matches[0])>0 and
                re.search(r"(?m)^OK$",text) is not None,"suite failure or missing totals: "+suite)
        rows.append(dict(suite=suite,passed=int(matches[0]),log_sha256=digest(log)))
    require(bound==fingerprint(),"suite or executable changed")
    rows.sort(key=lambda r:(-r["passed"],r["suite"]))
    count=sum(r["passed"] for r in rows)
    report=dict(status="passed",scope="Distinct test methods in seven fixed suites",
                passed=count,run=count,suites_by_method_count=rows,inputs=bound,
                semantic_coverage_percent=None,whole_native_verdict=False)
    (a.out/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
    print(count,"methods passed")

if __name__=="__main__":
    main()
