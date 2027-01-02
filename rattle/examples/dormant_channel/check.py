#!/usr/bin/env python3
# Copyright 2027 Open Rattle contributors
# SPDX-License-Identifier: Apache-2.0
"""Deterministic rational oracle, runtime truth-table mutants, and Antt negative controls."""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import argparse, json, subprocess, tempfile
HERE=Path(__file__).resolve().parent

def classify(finite, out, act):
    return 0 if not finite else 3 if out and act else 2 if out or act else 1

def check_math():
    values=list(map(F, (-2, "-1/2", 0, "1/2", 2)))
    count=0
    for w0,w1,b,v,x0,x1 in product(values,repeat=6):
        row_zero=w0==w1==0
        pre=w0*x0+w1*x1+b
        a=max(F(0),pre)
        c=v*a
        status=classify(True,v==0,row_zero and b<=0)
        if status>=2: assert c==0
        if status==3: assert v==a==0
        X=max(abs(x0),abs(x1))
        A=abs(b)+(abs(w0)+abs(w1))*X
        assert abs(c)<=abs(v)*A
        count+=1
    gated=0
    for gate,up,s,v in product(values, values, [F(0),F("1/2"),F(1)], values):
        a=gate*s*up
        status=classify(True,v==0,gate==0 or up==0)
        if status>=2: assert v*a==0
        if status==3: assert a==v==0
        assert abs(v*a)<=abs(v)*abs(gate)*abs(up)
        gated+=1
    # Positivity of bias invalidates incoming-only zero claim; exact gradients
    # can regrow one zero factor (SiLU'(0)=1/2 used as an assumed derivative).
    assert F(2)*max(F(0),F(1)) != 0
    assert F(1)*F(2) != 0   # outgoing gradient dY * A when outgoing column zero
    assert F(1)*F(1)*F("1/2") != 0  # input gradient with zero activation, nonzero derivative
    assert classify(False,True,True)==0
    return {"relu_cases":count,"gated_cases":gated,"concrete_negative_controls":4}

MUTANTS = (
 ("finite_gate_ignored", "if !finite { return 0; }", "if finite && false { return 0; }"),
 ("incoming_zero_ignores_bias","incoming_zero && bias_nonpositive","incoming_zero || bias_nonpositive"),
 ("gated_zero_ignores_bias","gate_row_zero && gate_bias_zero","gate_row_zero || gate_bias_zero"),
 ("one_zero_claims_both_gradients","if outgoing_zero && activation_zero { return 3; }","if outgoing_zero || activation_zero { return 3; }"),
 ("zero_scan_accepts_negative","*v != 0","*v > 0"),
)

def run_native(compiler, core):
    source=(HERE/"channel.rt").read_text()
    with tempfile.TemporaryDirectory(prefix="dormant-native-") as tmp:
        root=Path(tmp)
        def run(name,s):
            p=root/(name+".rt");p.write_text(s)
            exe=root/name
            res=subprocess.run([str(compiler),"build","--unproved","--crate-name","dormant","--output",str(exe),
                              f"core={core}",f"dormant={p},core"],capture_output=True,text=True,timeout=90)
            if res.returncode!=0: raise RuntimeError(res.stdout+res.stderr)
            return subprocess.run([str(exe)],timeout=10).returncode
        assert run("good",source)==0
        rejected=[]
        for name,old,new in MUTANTS:
            assert source.count(old)==1
            code=run(name,source.replace(old,new))
            assert code!=0,(name,code)
            rejected.append([name,code])
        return {"native_truth_table_cases":88,"native_scan_cases":4,"mutants_rejected":rejected}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--rattle",type=Path)
    ap.add_argument("--core",type=Path)
    args=ap.parse_args()
    result=check_math()
    if args.rattle and args.core: result.update(run_native(args.rattle,args.core))
    print(json.dumps(result,indent=2))
if __name__=="__main__": main()
