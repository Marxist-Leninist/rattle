#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run two Linux v6.8 signal-order litmus tests and six changed-barrier controls."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile


HERE = Path(__file__).resolve().parent
LINUX = {
    "tools/memory-model/linux-kernel.bell":"3a882ae3b3af95537f15ba0ca8f2572f3a16d16a349268b2117f0e1fc98794de",
    "tools/memory-model/linux-kernel.cat":"7a4dd2a8646d7ede296d9e6ef156a5b99e9d1176f35bddafa822086eb5be68e8",
    "tools/memory-model/linux-kernel.cfg":"02b56963156fdbf6698e9474bc5fdfabf4dfe0107657196aae6ee03ec3d3c80d",
    "tools/memory-model/linux-kernel.def":"d8c0fba0d5e9b8098ffc7633c091d34265965fa03e5091db422201f552aa52c4",
    "tools/memory-model/lock.cat":"d5b6984e9753bf9ae01718731579980b2a328f6ee9224991290daa39d6f7fbc2",
    "include/linux/sched.h":"be70b3be89004663fc7a2a242d8ad38bdc9fc31a4870a42a9a8c159b214b5409",
    "include/linux/thread_info.h":"928bedd0a91b7780c7ebd87e0c71b6416edd031e4f0ed60fa97f7e55a407e980",
    "include/linux/sched/signal.h":"a75bbac9ed66dba7336af437d3ed5ca8c8257e49aa439fdc571b7ff54820ccbf",
    "kernel/sched/core.c":"3e73572fcaaa2fa05d2622d39ed8eec795f249bdce8330ff5ed864e82959c518",
    "kernel/signal.c":"5e1b3e29e38e0aac4e426a3f0ffbaeb3081aae96261f05d62bf93b1634fa4aaa",
}
CASES = {
    "Schedule-Wake":"21fb7370de963803f66dd81fd7046151beaf6aea487b11a7542b8fba31099607",
    "StoreMB-Wake":"7267a962123b34f7808f32a8574b4a4bcd134e70a18eea298b45df275515d44b",
}


def require(ok, what):
    if not ok:
        raise ValueError(what)


def sha(data):
    return sha256(data).hexdigest()


def variants(name):
    raw = (HERE/(name+".litmus")).read_bytes()
    require(sha(raw) == CASES[name], "litmus source changed")
    text = raw.decode()
    left, right = text.split("\nP1(")
    mb = "  smp_mb__after_spinlock();\n"
    old, new = ((mb, "") if name == "Schedule-Wake" else
                ("smp_store_mb(*state, 1);", "WRITE_ONCE(*state, 1);"))
    require(left.count(old) == 1 and right.count(mb) == 1, "ambiguous barriers")
    yield name, "11", raw
    for suffix, mode in [("NoSleeper","01"), ("NoWaker","10"), ("Neither","00")]:
        first = left.replace(old, new) if mode[0] == "0" else left
        second = right.replace(mb, "") if mode[1] == "0" else right
        label = name+"-"+suffix
        modified = (first+"\nP1("+second).replace("C "+name+"\n","C "+label+"\n")
        yield label, mode, modified.replace("Result: Never","Result: Sometimes").encode()


def model_vectors(path):
    receipt = json.loads(path.read_bytes())
    require(receipt["status"] == "passed" and receipt["linked_model_verdict"] is True,
            "missing Rattle verdict")
    grouped = {"00":[], "01":[], "10":[], "11":[]}
    for row in receipt["cases"]["checks"]:
        mode = "".join(str(int(x)) for x in row["ordered"])
        grouped[mode].append(row["outcome"])
    for mode in grouped:
        require([grouped[mode].count(i) for i in range(4)] == receipt["cases"]["counts"][mode],
                "inconsistent model receipt")
    require(sum(map(len, grouped.values())) == 180, "incomplete rank coverage")
    return {mode: set(values) for mode, values in grouped.items()}


def validate(name, mode, text, outcomes):
    expected = {1,2,3} if mode == "11" else {0,1,2,3}
    rows = re.findall(r"^0:r0=([01]); 1:r0=([01]);$", text, re.M)
    states = {int(s) + 2*int(w) for s,w in rows}
    require(len(rows) == len(states) and states == expected, "wrong state set for "+name)
    require(outcomes is None or states == outcomes[mode], "Rattle/LKMM projections differ")
    result = "Never" if mode == "11" else "Sometimes"
    count = int(mode != "11")
    exact = [f"Test {name} Allowed", f"States {len(states)}",
             f"Positive: {count} Negative: 3", f"Observation {name} {result} {count} 3",
             "Condition exists (0:r0=0 /\\ 1:r0=0)"]
    for row in exact:
        require(text.splitlines().count(row) == 1, "missing herd7 result: "+row)
    require(len(re.findall("^Observation ", text, re.M)) == 1, "unexpected extra result")
    return {"barriers":mode, "observation":result, "possible_outcomes":sorted(states),
            "positive":count, "negative":3, "herd_output":text}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("linux", type=Path, help="unmodified v6.8 source root")
    parser.add_argument("--barrier-receipt", type=Path)
    parser.add_argument("--herd", default="herd7")
    parser.add_argument("--libdir", type=Path)
    parser.add_argument("--loader", type=Path, help="optional matching ELF interpreter for local packages")
    parser.add_argument("--emit", type=Path)
    args = parser.parse_args()
    if args.emit:
        args.emit.mkdir(parents=True, exist_ok=True)
    binary = Path(shutil.which(args.herd) or args.herd).resolve(strict=True)
    cmd = [binary]
    tools = {"herd7":sha(binary.read_bytes())}
    if args.loader:
        loader = args.loader.resolve(strict=True)
        cmd = [loader, "--library-path", loader.parent, binary]
        for file in (loader, loader.parent/"libc.so.6", loader.parent/"libm.so.6"):
            tools[file.name] = sha(file.read_bytes())
    if args.libdir:
        cmd.extend(["-set-libdir", args.libdir.resolve(strict=True)])
    libdir = Path(subprocess.check_output([*cmd, "-libdir"], text=True).strip())
    for file in ("cos-opt.cat", "cross.cat", "stdlib.cat"):
        tools[file] = sha((libdir/file).read_bytes())
    version = subprocess.check_output([*cmd,"-version"],text=True).strip()
    vectors = model_vectors(args.barrier_receipt) if args.barrier_receipt else None
    evidence = {"linux_tag":"v6.8", "source_hashes":LINUX, "tools":tools,
                "checker_sha256":sha(Path(__file__).read_bytes()), "herd7":version,
                "rattle_receipt_sha256":sha(args.barrier_receipt.read_bytes()) if vectors else None,
                "outcomes_match_rattle":True if vectors else None, "kernel_proved":False, "runs":{}}
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        for path, goal in LINUX.items():
            data = (args.linux/path).read_bytes()
            require(sha(data)==goal, "unreviewed Linux file "+path)
            if path.startswith("tools/memory-model/"):
                (root/Path(path).name).write_bytes(data)
        for fixture in CASES:
            for name, mode, source in variants(fixture):
                filename = name+".litmus"
                (root/filename).write_bytes(source)
                proc = subprocess.run([*cmd,"-conf","linux-kernel.cfg",filename],
                                      cwd=root, capture_output=True, timeout=30, check=True, text=True)
                require(not proc.stderr, "herd7 diagnostic "+proc.stderr[:250])
                record = validate(name, mode, proc.stdout, vectors)
                record["litmus_sha256"] = sha(source)
                evidence["runs"][name] = record
                if args.emit:
                    (args.emit/filename).write_bytes(source)
                    (args.emit/(name+".log")).write_text(proc.stdout)
    require(len(evidence["runs"]) == 8, "incomplete coverage")
    print(json.dumps(evidence, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
