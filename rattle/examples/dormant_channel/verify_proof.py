#!/usr/bin/env python3
# Copyright 2027 Open Rattle contributors
# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import argparse, json, subprocess, tempfile
HERE=Path(__file__).resolve().parent
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--antt",required=True,type=Path)
    p.add_argument("--lib",required=True,type=Path)
    args=p.parse_args()
    ant=args.antt.resolve(strict=True)
    lib=args.lib.resolve(strict=True)
    source=(HERE/"src/Lib.antt").read_text()
    neg=(HERE/"negative.antt").read_text()
    with tempfile.TemporaryDirectory(prefix="dormant-proof-") as tmp:
        root=Path(tmp)
        (root/"src").mkdir()
        project={"name":"DormantChannel","src":"src","native-extensions":["nat"],
                 "mounts":{"std":str(lib),"native":str(lib/"native")}}
        (root/"antt-project.json").write_text(json.dumps(project))
        mod=root/"src/Lib.antt"
        mod.write_text(source)
        def run(*cmd):
            return subprocess.run([str(ant),*cmd,str(root)],capture_output=True,text=True,timeout=180)
        check=run("check","--no-cache","-j","1")
        assert check.returncode==0 and "28 declaration(s) admitted, 0 rejected, 0 with holes" in check.stdout+check.stderr
        report=run("report","--no-cache")
        assert report.returncode==0,report.stderr
        r=json.loads(report.stdout)
        t=r["trust"]
        assert r["verdict"]=="accepted" and not t["assumed"] and not t["native_warnings"] and not t["on_trust_by_module"]
        assert t["native_extensions_by_the_project_file"]==["nat"]
        mod.write_text(source+neg)
        bad=run("check","--no-cache","-j","1")
        log=bad.stdout+bad.stderr
        assert bad.returncode!=0 and "28 declaration(s) admitted, 4 rejected, 0 with holes" in log
        for name in ("wrong_nonzero_contribution","wrong_positive_bias_zero","wrong_output_gradient_zero","wrong_gated_nonzero_zero"):
            assert name in log
        print(json.dumps({"declarations_admitted":28,"false_controls_rejected":4,
                          "assumed_axioms":len(t["assumed"]),"native_warnings":len(t["native_warnings"]),
                          "native_extensions":t["native_extensions_by_the_project_file"],"trust_clean":t["clean"]},indent=2))
if __name__=="__main__": main()
