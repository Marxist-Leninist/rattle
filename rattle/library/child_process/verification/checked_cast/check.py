#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Verify the scalar codec witness and checked Boolean copy in Rattle."""
from pathlib import Path
import argparse, hashlib, json, resource, shutil, subprocess, sys, time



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
    for f in ("main.rt", "Lib.antt", "check.py"):
        inputs[here/f] = sha256(here/f)
    code = (here/"main.rt").read_text()
    cases={"proof_domain":"all 256 u8 values and both prior Boolean states","write_inputs":512,"runtime_examples":[2,0,1,255]}
    faults={
        "read_invalid":("if x == 1", "if x <= 2", "decode_byte"),
        "lose_old":("        false\n    }","        *slot = false;\n        false\n    }","write_back"),
        "flip":("*slot = value;", "*slot = !value;", "write_back"),
    }
    for name, (a,b,_) in faults.items():
        if code.count(a) != 1:
            raise RuntimeError("Ambiguous mutation")
        altered = out/(name+".rt")
        altered.write_text(code.replace(a,b))
        inputs[altered] = sha256(altered)
    ant = (here/"Lib.antt").read_text()
    before = "(bool_layout x86_64).decode two ≡ none"
    if ant.count(before) != 1:
        raise RuntimeError("Missing bool codec witness")
    bad = out/"bad_codec.antt"
    bad.write_text(ant.replace(before, "(bool_layout x86_64).decode two ≡ some (Value.bool true)"))
    inputs[bad] = sha256(bad)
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
                  logic=libraries, generic_cast_proved=False)
    def save():
        normalized = json.dumps(result, indent=2)
        for directory, tag in ((here,"$CAST"), (base,"$CORE_RUN"), (out,"$WORK"), (source,"$SOURCE"), (compiler,"$COMPILER")):
            normalized = normalized.replace(str(directory), tag)
        (out/"receipt.json").write_text(normalized+"\n")
    def run(name, args, reject=None):
        args = list(map(str,args))
        log = out/(name+".log")
        start = time.monotonic()
        with log.open("w") as f:
            rc = subprocess.call(args,cwd=out,stdout=f,stderr=subprocess.STDOUT,timeout=180)
        text = log.read_text()
        ok = rc == 0 if reject is None else (rc == 1 and
            "`"+reject+"` has goals that its tactic doesn't prove" in text)
        if reject == "bad_codec":
            ok = (rc == 1 and "read_bool = refl" in text and
                  "none (some (bool true))" in text and "none none" in text)
        result["steps"].append(dict(name=name,command=args,returncode=rc,accepted=ok,
                                    seconds=round(time.monotonic()-start,3),log_sha256=sha256(log)))
        save()
        print(name,rc,ok,flush=True)
        if not ok:
            raise RuntimeError("Inspect "+str(log))
    common = ["--crate-name","byte_cast","--threads",1]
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
    run("bad_codec",[compiler,"theorem",*common,*libs,"--output",out/"bad_codec.theorem",
                     "--antt","Lib.antt="+str(bad),here/"main.rt"],"bad_codec")
    typing = out/"main.typing"
    run("typing",[compiler,"typing",*common,*libs,"--output",typing,theorem])
    inputs[typing] = sha256(typing)
    exe = out/"byte_cast"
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
