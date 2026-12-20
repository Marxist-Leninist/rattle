#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Link the Rattle child monitor with a conditional verdict, then test the exact output."""
from pathlib import Path
import argparse, hashlib, json, shutil, subprocess, sys, time
import re


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for item in ("compiler", "source-root", "core-run", "work-dir"):
        p.add_argument("--" + item, required=True, type=Path)
    p.add_argument("--child-process", type=Path, help="Default: child_process under source root")
    p.add_argument("--cc", default="cc")
    args = p.parse_args()
    cc = Path(shutil.which(args.cc) or args.cc).resolve(strict=True)
    child = (args.child_process or args.source_root / "rattle/library/child_process").resolve()
    source, base = args.source_root.resolve(), args.core_run.resolve()
    compiler, out = args.compiler.resolve(), args.work_dir.resolve()
    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(source / "rattle/library/child_process/verification/rattle_lifecycle"))
    import verify
    from verify import sha256, require_same, tree_fingerprint
    prior, receipt_hash = verify.load_reuse_receipt(base / "receipt.json")
    if prior.get("core_theorem_checked") is not True or prior["reused_checked_logic"] or prior["reused_core_artifacts"]:
        raise RuntimeError("Expected a fresh complete upstream or full profile run")
    accepted = {s["name"] for s in prior["steps"] if s.get("returncode") == 0}
    if not {"logic", "core_contracts", "core_theorem", "core_typing"} <= accepted:
        raise RuntimeError("Missing successful upstream steps")
    if prior["core_proof"].get("sliced") is not True:
        raise RuntimeError("A hosted verdict needs the sliced core theorem")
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
    for f in (here/"main.rt", here/"Lib.antt", here/"build.py", here/"host.c",
              child/"abi.h", child/"linux.c", cc):
        inputs[f] = sha256(f)
    model = (here/"main.rt").read_text()
    faults = {
        "wrong_signal_offset": ("return raw - 128;", "return raw - 129;", "status"),
        "wrong_deadline": ("if finished != 256 { return 124; }",
                           "if finished != 256 { return 123; }", "escalate"),
        "invalid_stop": ("sg_stop(1)", "sg_stop(2)", "escalate"),
        "wrong_failure_status": ("if code < 0 { 125 }", "if code < 0 { 126 }", "finish"),
    }
    for name, (old,new,_) in faults.items():
        if model.count(old) != 1:
            raise RuntimeError("Ambiguous control " + name)
        data = model.replace(old,new).encode()
        (out/(name+".rt")).write_bytes(data)
        inputs[out/(name+".rt")] = hashlib.sha256(data).hexdigest()

    def validate():
        for f, digest in inputs.items():
            require_same(str(f), digest, sha256(f))
        for folder in ("src", "specs", "lemmas", "proofs"):
            d = source/"rattle/library/core"/folder
            actual = tree_fingerprint(d) if d.exists() or d.is_symlink() else {"missing":True}
            require_same(str(d), prior["dependency_provenance"]["core_sources"][folder], actual)
        return verify.logic_inputs(logic, manifest)

    libraries = validate()
    cache = out/"checked_logic"
    shutil.copytree(base/"checked_logic", cache)
    require_same("copied cache", prior["dependency_provenance"]["checked_logic"], tree_fingerprint(cache))
    result = dict(status="running", steps=[], core_receipt_sha256=receipt_hash,
                  core_proof=prior["core_proof"], input_hashes={str(f):d for f,d in inputs.items()},
                  logic=libraries, foreign_contracts_assumed=True, conditional_mir_verdict=False,
                  compiler_proved=False, c_host_proved=False, kernel_proved=False,
                  native_executable_proved=False, byte_check_scope="Before and after the run")

    def save():
        (out/"receipt.json").write_text(json.dumps(result,indent=2)+"\n")

    def run(name, args, expected=0, diagnostic=None):
        args = list(map(str,args))
        if "--unproved" in args:
            raise RuntimeError("This builder requires a verdict")
        log = out/(name+".log")
        start = time.monotonic()
        with log.open("wb") as f:
            rc = subprocess.call(args,cwd=out,stdout=f,stderr=subprocess.STDOUT,timeout=180)
        ok = rc == expected and (diagnostic is None or diagnostic in log.read_text())
        result["steps"].append(dict(name=name,command=args,returncode=rc,expected=expected,
                                    accepted=ok,seconds=round(time.monotonic()-start,3),
                                    log_sha256=sha256(log)))
        save()
        print(name,rc,ok,flush=True)
        if not ok:
            raise RuntimeError("Unexpected outcome, inspect "+str(log))

    run("host_compiler",[cc,"--version"])
    common = ["--crate-name","monitor","--threads",2]
    run("linux_logic",[compiler,"logic",*common,*logic,"--output",cache])
    checked = tree_fingerprint(cache)
    common += ["--library-crates","core"]
    proof = [*common,*logic,"--checked-logic",cache]
    interfaces = ["--interface",deps/"core.rti","--codegen-interface",deps/"core.rtc"]
    libs = [*interfaces, "--contracts",deps/"core.contracts"]
    theorem = out/"monitor.theorem"
    for name in ("theorem", *faults):
        f = here/"main.rt" if name=="theorem" else out/(name+".rt")
        artifact = theorem if name=="theorem" else out/(name+".theorem")
        command = [compiler,"theorem",*proof,*libs,"--output",artifact,
                   "--antt","Lib.antt="+str(here/"Lib.antt"),f]
        if name == "theorem":
            run(name,command)
            inputs[theorem] = sha256(theorem)
        else:
            run(name,command,1,"`"+faults[name][2]+"` has goals that its tactic doesn't prove")
    typing = out/"monitor.typing"
    run("typing",[compiler,"typing",*proof,*libs,"--output",typing,theorem])
    inputs[typing] = sha256(typing)

    # The ordinary objects only identify foreign symbols for the host image.
    # The final application is built from the two theorems by verdict.
    raw = out/"core.rto"
    app = out/"monitor.rto"
    symbols = out/"imports.o"
    image = out/"image"
    run("core_object",[compiler,"object","--crate-name","core","--library-crates","core",
                       "--threads",2,"--baseline","--output",raw,source/"rattle/library/core/src/lib.rt"])
    inputs[raw] = sha256(raw)
    run("monitor_object",[compiler,"object",*common,*interfaces,
                          "--baseline","--output",app,here/"main.rt"])
    inputs[app] = sha256(app)
    run("imports",[compiler,"imports",*common,"--output",symbols,raw,app])
    inputs[symbols] = sha256(symbols)
    run("image",[cc,"-std=c11","-O2","-Wall","-Wextra","-Werror","-pthread",
                 "-I",child,"-include",child/"abi.h",symbols,child/"linux.c",here/"host.c","-o",image])
    inputs[image] = sha256(image)
    names = ["setup","spawn","poll","deadline","pause","stop","grace","reap","release"]
    axioms = [word for s in names for word in ("--axiom","monitor::sg_"+s)]
    verdict = [compiler,"verdict",*proof,"--image",image]
    run("missing_release",[ *verdict,*axioms[:-2],"--output",out/"disallowed",core,theorem],
        1,"the program takes the contract of `monitor::sg_release` as an axiom, and no `--axiom` allows that")
    if (out/"disallowed").exists():
        raise RuntimeError("Failed verdict left an executable")
    exe = out/"monitor"
    claims = out/"monitor.axioms"
    run("verdict",[*verdict,*axioms,"--output",exe,core,theorem],
        diagnostic="this verdict is conditional")
    inputs[exe], inputs[claims] = sha256(exe), sha256(claims)
    actual = re.findall(r"^axiom ([^,]+), of the symbol `([^`]+)`$",claims.read_text(),re.M)
    require_same("printed axiom bindings", sorted(("monitor::sg_"+s,"sg_"+s) for s in names),sorted(actual))
    if len(re.findall(r"^axiom ",claims.read_text(),re.M)) != len(names):
        raise RuntimeError("Unrecognized additional axiom")
    require_same("sources before execution",libraries,validate())
    run("usage",[exe],2,"Usage: monitor")
    run("true",[exe,"3","/bin/true"])
    run("false",[exe,"3","/bin/false"],1)
    run("deadline",[exe,"1","/bin/sleep","5"],124,"Deadline reached")
    require_same("inputs at completion",libraries,validate())
    require_same("checked logic at completion",checked,tree_fingerprint(cache))
    result.update(status="passed",conditional_mir_verdict=True,axioms=actual,
                  executable_sha256=inputs[exe],axiom_file_sha256=inputs[claims],
                  theorem_sha256=inputs[theorem],typing_sha256=inputs[typing],
                  image_sha256=inputs[image],objects={p.name:inputs[p] for p in (raw,app,symbols)})
    save()


if __name__ == "__main__":
    main()
