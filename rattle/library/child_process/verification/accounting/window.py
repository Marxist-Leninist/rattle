#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Private, on-demand observations bracketing the existing pidfd_pid check."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from ledger import Ledger, require, digest

BASE = Path(__file__).resolve().parents[1] / "kernel/native"
CHECK = BASE / "check.py"
CAPTURE = BASE / "capture.py"
PINS = {CHECK:"801195b2c51a37b78bbae61b2a1bbc9bb3001a286216918e6a37dbd78745dd6a",
        CAPTURE:"3da45f450993757ba113b07c0d927a9cbe4f092cc2f1e83ee470c83a102ca006"}
SIZES = {"__fentry__":15, "pidfd_pid":52, "__x86_return_thunk":1}
SOLVER = "c05be002097e2f2106efeeac03e58032e3f5cca10104f95d7a0ddc0bd3f907cb"
IMAGE = "81b31b1bec47f214537841200b476efac26a5ccae30c368f195cd44e802d470b"

def read(path):
    return json.loads(path.read_bytes())

def positions(report):
    require(report["complete"] is True and report["status"] == "proved_under_stated_model"
            and report["image_sha256"] == IMAGE and report["checker_sha256"] == PINS[CHECK]
            and report["solver_sha256"] == SOLVER, "unexpected proof inputs or outcome")
    out = {}
    for item in report["decoded_instructions"]:
        start = int(item["pc"],16)
        data = bytes.fromhex(item["hex"])
        require(len(data) == item["size"] > 0, "wrong length")
        bases = {k:int(report["symbols"][k]["address"],16) for k in SIZES}
        names = [k for k,b in bases.items() if b <= start and start + len(data) <= b + SIZES[k]]
        require(len(names)==1, "nonunique symbol")
        for i,byte in enumerate(data):
            key = (names[0],start-bases[names[0]]+i)
            require(key not in out, "overlapping decode")
            out[key] = byte
    require(len(out) == report["covered_instruction_bytes"], "coverage mismatch")
    return out

def compare(ledger, disk, live):
    require(disk["mode"]=="on-disk-image" and live["mode"]=="captured-runtime-snapshot"
            and all(disk[k]==live[k] for k in ("build_id","text_bytes","system_map_sha256",
                                               "image_sha256","checker_sha256")), "unrelated evidence")
    left,right = positions(disk),positions(live)
    keys = left.keys() | right.keys()
    common = left.keys() & right.keys()
    equal = sum(ledger.gate("shared",True,k in left,k in right,left.get(k)==right.get(k))
                for k in keys)
    def count(points):
        return sum(ledger.union([(i,i+1) for s,i in points if s==name]) for name in SIZES)
    require(count(keys) == len(left)+len(right)-len(common), "projection mismatch")
    return {"disk":count(left),"runtime":count(right),"text_reference":disk["text_bytes"],
            "distinct_symbol_offsets":count(keys),"common_offsets":count(common),
            "identical_at_common_offsets":equal,"different_at_common_offsets":len(common)-equal,
            "disk_only_offsets":count(left.keys()-right.keys()),
            "runtime_only_offsets":count(right.keys()-left.keys())}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("ledger","image","system-map","z3","output"):
        p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args()
    os.umask(0o077)
    out=a.output.resolve()
    out.mkdir(mode=0o700,parents=True,exist_ok=False)
    ledger=Ledger(a.ledger)
    pins={**PINS,a.z3:SOLVER,a.image:IMAGE,ledger.path:ledger.hash}
    def unchanged():
        require(all(digest(f)==v for f,v in pins.items()),"changed proof input")
    def run(tool,*args):
        require(digest(tool)==PINS[tool],"unreviewed command")
        with (out/"private.log").open("ab") as log:
            subprocess.run([sys.executable,"-B",tool,*args],check=True,timeout=55,
                           stdout=log,stderr=subprocess.STDOUT)
    def check(name,snapshot=None):
        dest=out/name
        run(CHECK,"--image",a.image,"--system-map",a.system_map,"--z3",a.z3,"--output",dest,
            *(["--snapshot",snapshot] if snapshot else []))
        result=read(dest/"summary.json")
        if snapshot:
            require(result["snapshot_receipt_sha256"]==digest(snapshot),"unbound evidence")
        return result
    def sample(name):
        run(CAPTURE,"--output",out/name)
        receipt=out/name/"receipt.json"
        r=read(receipt)
        require(r["status"]=="captured" and r["capture_source_sha256"]==PINS[CAPTURE] and
                len(r["selected_ranges"])==3 and r["bytes_read_from_kernel_memory"]==68,
                "incomplete sample")
        rows={}
        for item in r["selected_ranges"]:
            key=item["name"]
            require(key in SIZES and key not in rows,"unknown or repeated range")
            f=receipt.parent/(key+"-running.bin")
            require(len(f.read_bytes())==item["size"]==SIZES[key] and digest(f)==item["sha256"]
                    and f.read_bytes().hex()==item["bytes_hex"] and item["address"]==r["symbols"][key],
                    "snapshot binding")
            rows[key]=item["sha256"]
        return receipt,r,rows
    unchanged()
    tests=ledger.selftest()
    disk=check("disk")
    boot=lambda:Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    machine=boot()
    started=time.clock_gettime_ns(time.CLOCK_BOOTTIME)
    first,x,xb=sample("before")
    live=check("live",first)
    second,y,yb=sample("after")
    duration=time.clock_gettime_ns(time.CLOCK_BOOTTIME)-started
    ok=ledger.gate("admit",True, bool(machine) and machine==x["boot_id"]==y["boot_id"]==boot(),
                   x["gnu_build_id"]==y["gnu_build_id"]==disk["build_id"] and
                   x["kernel_notes_sha256"]==y["kernel_notes_sha256"] and x["symbols"]==y["symbols"],
                   0<=duration<=60_000_000_000,xb==yb)
    require(ok and digest(first)==live["snapshot_receipt_sha256"],"sample rejected")
    comparison=compare(ledger,disk,live)
    unchanged()
    summary={"status":"matching_samples_bracketing_one_validation","samples":2,
             "continuous_stability_proved":False,"sample_window_ns":duration,
             "max_window_ns":60_000_000_000,"capture_bytes_per_sample":sum(SIZES.values()),
             "projection":comparison,"ledger_sha256":ledger.hash,"controls":tests,
             "private_evidence_sha256":{f:digest(out/f) for f in
                  ("disk/summary.json","live/summary.json","before/receipt.json","after/receipt.json")}}
    (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary))

if __name__=="__main__":
    main()
