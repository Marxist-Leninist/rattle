#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check all six-event visibility cases and prove the acyclic publication theorem."""
from pathlib import Path
import argparse, hashlib, json, resource, shutil, subprocess, sys, time
from cases import generate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for item in ("compiler", "source-root", "core-run", "work-dir"):
        p.add_argument("--" + item, required=True, type=Path)
    args = p.parse_args()
    source, base = args.source_root.resolve(), args.core_run.resolve()
    compiler, out = args.compiler.resolve(), args.work_dir.resolve()
    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(source / "rattle/library/child_process/verification/rattle_lifecycle"))
    import verify
    from verify import sha256, require_same, tree_fingerprint
    prior, receipt_hash = verify.load_reuse_receipt(base / "receipt.json")
    if prior.get("core_theorem_checked") is not True or prior["reused_checked_logic"] or prior["reused_core_artifacts"]:
        raise RuntimeError("Expected a fresh complete upstream or full profile run")
    required = {"logic","core_contracts","core_theorem","core_typing"}
    success = {s["name"] for s in prior["steps"] if s.get("returncode") == 0}
    if not required <= success or not prior["core_proof"].get("sliced"):
        raise RuntimeError("Expected successful upstream steps and sliced theorem")
    out.mkdir(parents=True, mode=0o700, exist_ok=False)
    core = base / "core.theorem"
    deps = base / "core"
    manifest = out / "logic.hashes"
    logic = verify.make_logic(source, out)
    verify.check_reuse(prior, compiler=sha256(compiler), manifest=sha256(manifest),
                       checked_logic=tree_fingerprint(base / "checked_logic"))
    host = source / "rattle/logic/linux/host/src"
    files = sorted(p.relative_to(host).as_posix() for p in host.rglob("*.antt"))
    data = b"".join((host / f).read_bytes()+b"\0" for f in files)
    h = hashlib.sha256(len(data).to_bytes(8, "little")+data).hexdigest()
    with manifest.open("a") as f:
        print("RattleLinuxHost", h, *files, file=f)
    logic.extend(["--logic", "RattleLinuxHost="+str(host)])
    inputs = {base/"receipt.json": receipt_hash, compiler: prior["compiler_sha256"],
              core: prior["core_proof"]["theorem_sha256"],
              base/"core.typing": prior["core_proof"]["typing_sha256"],
              Path(verify.__file__): prior["verifier_sha256"], manifest:sha256(manifest)}
    for name in ("core.rti", "core.rtc", "core.contracts", "core.contracts.below",
                 "core.contracts.layouts", "core.contracts.records"):
        inputs[deps/name] = prior["dependency_hashes"][name]
    for f in ("main.rt", "Lib.antt", "check.py", "cases.py"):
        inputs[here/f] = sha256(here/f)
    code = (here/"main.rt").read_text()
    tests, cases = generate()
    if len(cases["checks"]) != 180 or len({(*r["ranks"], *r["ordered"]) for r in cases["checks"]}) != 180:
        raise RuntimeError("Admission count or uniqueness failure")
    if not code.endswith(tests):
        raise RuntimeError("Probe table drifted")
    faults = {
        "missing_sleeper_barrier": (
            "requires sleeper_order { sleeper_barrier ≡ true → visible_state < read_pending }",
            "requires sleeper_order { sleeper_barrier ≡ true → issue_state < read_pending }", "classify"),
        "missing_waker_barrier": (
            "requires waker_order { waker_barrier ≡ true → visible_pending < read_state }",
            "requires waker_order { waker_barrier ≡ true → issue_pending < read_state }", "classify"),
        "bad_read": ("if visible_state < read_state { return 2; }",
                     "if visible_state < read_state { return 0; }", "classify"),
        "bad_dual_hit": ("if visible_state < read_state { return 3; }",
                         "if visible_state < read_state { return 1; }", "classify"),
    }
    for name, (a,b,_) in faults.items():
        if code.count(a) != 1:
            raise RuntimeError("Ambiguous mutation")
        altered = out/(name+".rt")
        altered.write_text(code.replace(a,b))
        inputs[altered] = sha256(altered)
    def validate():
        for f, digest in inputs.items():
            require_same(str(f), digest, sha256(f))
        return verify.logic_inputs(logic, manifest)
    libraries = validate()
    cache = out/"checked_logic"
    shutil.copytree(base/"checked_logic", cache)
    require_same("copied cache", prior["dependency_provenance"]["checked_logic"], tree_fingerprint(cache))
    result = dict(status="running", steps=[], cases=cases, core_receipt_sha256=receipt_hash,
                  core_proof=prior["core_proof"], input_hashes={str(f):d for f,d in inputs.items()},
                  logic=libraries, linux_kernel_proved=False, hosted_monitor_proved=False)
    def save():
        (out/"receipt.json").write_text(json.dumps(result,indent=2)+"\n")
    def run(name, args, reject=None):
        args = list(map(str,args))
        log = out/(name+".log")
        start = time.monotonic()
        with log.open("w") as f:
            rc = subprocess.call(args,cwd=out,stdout=f,stderr=subprocess.STDOUT,timeout=180)
        text = log.read_text()
        ok = rc == 0 if reject is None else (rc == 1 and
            "`"+reject+"` has goals that its tactic doesn't prove" in text)
        result["steps"].append(dict(name=name,command=args,returncode=rc,accepted=ok,
                                    seconds=round(time.monotonic()-start,3),log_sha256=sha256(log)))
        save()
        print(name,rc,ok,flush=True)
        if not ok:
            raise RuntimeError("Inspect "+str(log))
    common = ["--crate-name","visibility","--threads",1]
    run("logic",[compiler,"logic",*common,*logic,"--output",cache])
    checked = tree_fingerprint(cache)
    common += ["--library-crates","core",*logic,"--checked-logic",cache]
    libs = ["--interface",deps/"core.rti","--codegen-interface",deps/"core.rtc",
            "--contracts",deps/"core.contracts"]
    for name in ("theorem", *faults):
        f = here/"main.rt" if name=="theorem" else out/(name+".rt")
        run(name,[compiler,"theorem",*common,*libs,"--output",out/(name+".theorem"),
                  "--antt","Lib.antt="+str(here/"Lib.antt"),f],
            faults[name][2] if name in faults else None)
        if name=="theorem":
            theorem = out/"theorem.theorem"
            inputs[theorem] = sha256(theorem)
    typing = out/"main.typing"
    run("typing",[compiler,"typing",*common,*libs,"--output",typing,theorem])
    inputs[typing] = sha256(typing)
    exe = out/"visibility"
    run("verdict",[compiler,"verdict","--baseline",*common,"--output",exe,core,theorem])
    inputs[exe] = sha256(exe)
    require_same("sources before execution",libraries,validate())
    run("execute",[exe])
    require_same("sources after execution",libraries,validate())
    require_same("checked logic after execution",checked,tree_fingerprint(cache))
    result.update(status="passed", linked_model_verdict=True, executable_sha256=inputs[exe],
                  max_child_rss_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
                  theorem_sha256=inputs[theorem], typing_sha256=inputs[typing])
    save()


if __name__ == "__main__":
    main()
