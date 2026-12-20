#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Replay set arithmetic from reviewed evidence. Does not rerun proofs."""
from collections import defaultdict
from pathlib import Path
import argparse, json
from struct import unpack_from
from ledger import Ledger, require, digest
from compose import MONITOR, ROOT, Frames, ABI, Image, sites

HERE=Path(__file__).resolve().parent
def read(file, expected):
    p=HERE/file
    require(digest(p)==expected,"changed evidence "+file)
    return json.loads(p.read_bytes())

def measure(ledger,exe,export=None):
    require(digest(exe)==MONITOR,"wrong monitor ELF")
    image=Image(exe.read_bytes())
    prior=read("evidence/frames.json","9e89271957a25aa4d8d8e160424ebdedbac6c58b19ba1d145f9441eefe42f253")
    stop=read("evidence/stop.json","fc0ee4db37e7732b623e42d5aba7e95778b5fe60d07b0a66632ea5a3d5be844d")
    require(prior["elf_sha256"]==stop["elf_sha256"]==MONITOR,"mismatched artifacts")
    require(stop["validator_sha256"]==digest(HERE/"stop.py"),"changed stop validator")
    spans=[]
    bodies=[]
    checked=[]
    # Reviewed satisfiable relative byte ranges from the original C validator.
    relative={"wait":[(0,93),(96,135),(144,159)],"release":[(0,9),(16,21)],
              "stop":stop["relative_spans"],"spawn":[]}
    for op in ("spawn","wait","release","stop"):
        name="rt_child_"+op
        _,code,offset=image.function(name,".text")
        bodies.append((offset,offset+len(code)))
        if op=="stop":
            require(offset==stop["file_offset"] and len(code)==stop["symbol_bytes"],"stop mapping")
        for lo,hi in relative[op]:
            require(0<=lo<hi<=len(code),"range outside symbol")
            checked.append((offset+lo,offset+hi))
        frame=Frames(image,op)
        frame.query()
        spans.extend(frame.bounds)
        start,code,off=image.function(name)
        spans.append((off,off+len(code)))
        stub=start+7+unpack_from("<i",code,3)[0]-unpack_from("<I",code,9)[0]
        _,base=image.code(".rattle.imports",stub,6)
        spans.append((base,base+6))
    antt=sites(image)
    union=ledger.union
    require(union(antt+spans)==union(spans)==prior["wrapper_adapter_import_bytes"],"site overlap")
    require(union(checked)==prior["c_reachable_bytes"]+stop["selected_bytes"],"C overlap")
    all_spans=spans+checked+antt
    require(union(all_spans)==union(spans)+union(checked),"unexpected intersection")
    regions=[(s[4],s[4]+s[5]) for s in image.sections if s[2]&6==6 and s[1]==1]
    require(union(regions+all_spans)==union(regions)==prior["all_executable_section_bytes"],
            "selection outside executable sections")
    review=read("../kernel/extended/review.json","4e9781502dff06151749e4b51ac86c365cd03317aa4c9656b44f6aedde370864")
    src=read("evidence/sources.json","352cf83bd1be9f437fd2ca8b44d85a0b2a936f98faf781303f57b9a0b470526a")
    inventory=review["combined_source_inventory"]
    require(src["original_summary_sha256"]==inventory["previous_summary_sha256"],"baseline")
    wake=read("../kernel/extended/source/wakeup/receipt.json",review["wakeup"]["receipt_sha256"])
    pins=dict(src["baseline_pins"])
    upstream=src["baseline_file_lines"]
    headers=0
    for path,(h,n) in src["added_file_line_counts"].items():
        require(path not in pins,"repeated denominator")
        pins[path]=h
        if path.startswith("kernel/"):
            upstream+=n
        else:
            headers+=n
    require(all(pins[k]==v for k,v in wake["sources"].items()),"incompatible versions")
    grouped=defaultdict(list)
    for row in inventory["ranges"]:
        path=row["path"]
        lo,hi=row["start_line"],row["end_line"]
        require(path in pins and 1<=lo<=hi,"unknown file or range")
        if path in src["added_file_line_counts"]:
            require(hi<=src["added_file_line_counts"][path][1],"outside file")
        grouped[path,pins[path]].append((lo-1,hi))
    kernel=sum(union(x) for (path,_),x in grouped.items() if path.startswith("kernel/"))
    header=sum(union(x) for (path,_),x in grouped.items() if not path.startswith("kernel/"))
    require(kernel+header==inventory["unique_selected_span_lines"],"span totals")
    window=read("evidence/window.json","26020441614143537b729570afc2269cd7c4e43dfef0714122bb9f102b5d802a")
    z=window["projection"]
    require(z["disk"]+z["runtime"]-z["common_offsets"]==z["distinct_symbol_offsets"] and
            z["common_offsets"]==z["identical_at_common_offsets"]+z["different_at_common_offsets"],
            "invalid kernel projection")
    gcd=json.loads((ROOT/"core/gcd/summary.json").read_bytes())
    memory=[]
    for step in gcd["steps"]:
        x=step["sampled_peak_virtual_bytes"]
        y=step["peak_child_rss_bytes"]
        require(ledger.query("fits",x,0,8*2**30,0)==1 and
                ledger.query("fits",y,0,4*2**30,1)==1,"recorded resource budget")
        memory.append([step["name"],x,y])
    require(digest(exe)==MONITOR and digest(ledger.path)==ledger.hash,"changed binaries")
    if export is not None:
        # Input format for the independent, representation-aware coverage ledger.
        art="monitor"
        manifest=dict(schema_version=1, artifacts=[dict(id=art,sha256=MONITOR,representation="linked_elf",
            object_instance="Pinned default monitor",coordinate_space="artifact_byte_offset",
            unit="byte",extent=[[0,len(image.raw)]])], nodes=[],claims=[],measurements=[])
        for dep in ("compiler-and-validator","loader-and-memory","external-call-contracts",
                    "quiet64-profile","kernel-and-scheduler"):
            assumed=dep!="kernel-and-scheduler"
            manifest["nodes"].append(dict(id=dep,kind="assumption" if assumed else "unresolved",
                status="assumed" if assumed else "open",dependencies=[],evidence_sha256=None))
        dependencies=[k["id"] for k in manifest["nodes"]]
        eligible=[(k,raw) for k,raw in (("adapter",spans),("postfetch",antt),
            ("stop",checked[-len(relative["stop"]):]),("wait-release",checked[:-len(relative["stop"])]))]
        for key,ranges in eligible:
            record={"postfetch":ROOT/"native_execution/summary.json","stop":HERE/"evidence/stop.json"}.get(key,
                HERE/"evidence/frames.json")
            manifest["nodes"].append(dict(id=key+"-result",kind="theorem",status="accepted",
                dependencies=dependencies,evidence_sha256=digest(record)))
            manifest["claims"].append(dict(id=key,artifact_id=art,node_id=key+"-result",
                property=key+"-conditional",mode="instruction_semantics" if key=="postfetch"
                else "conditional_contract",ranges=ranges))
        for label,denom,keys in (("c-body-selection",bodies,["wait-release","stop"]),
                 ("file-selection",regions,[k for k,_ in eligible])):
            manifest["measurements"].append(dict(id=label,label=label,kind="selection_ratio",
                artifact_id=art,denominator=denom,claim_ids=keys))
        with export.open("x") as target:
            target.write(json.dumps(manifest,indent=2)+"\n")
    def row(n,d):
        return dict(selected=n,reference=d,percent=round(100*n/d,9))
    return dict(monitor_sha256=MONITOR, arithmetic_controls=ledger.selftest(),
        c_exports=row(union(checked),union(bodies)),wrapper_adapter_import_bytes=union(spans),
        antt_in_wrapper_bytes=union(antt),antt_additional_bytes=union(spans+antt)-union(spans),
        selected_elf_offsets=row(union(all_spans),union(regions)),upstream_c_lines=row(kernel,upstream),
        ubuntu_header_lines=row(header,headers),source_inventory=row(kernel+header,upstream+headers),
        distinct_functions=len({(r["path"],r["start_line"]) for r in inventory["ranges"]}),
        kernel_projection=z,core_step_virtual_and_rss_bytes=memory,whole_core_proved=False,
        compiler_correctness_percent=None,kernel_correctness_percent=None,whole_native_verdict=False)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ledger",type=Path,required=True)
    p.add_argument("--elf",type=Path,required=True)
    p.add_argument("--manifest-output",type=Path)
    args=p.parse_args()
    print(json.dumps(measure(Ledger(args.ledger),args.elf,args.manifest_output),indent=2))
