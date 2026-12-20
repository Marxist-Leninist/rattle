#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check the production lifecycle helpers with Rattle/AnTT and negative controls.

This checks helper MIR given core's contracts. It does not check core's theorem,
the C bridge, Linux, or a linked executable verdict.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compiler", default=os.environ.get("RATTLE", "rattle"))
    parser.add_argument("--source-root", type=Path,
                        help="Full matching Rattle repository (including resolved source links)")
    parser.add_argument("--work-dir", type=Path, required=True,
                        help="A new directory; every proof output/cache is created fresh")
    parser.add_argument("--checked-logic", type=Path,
                        help="Reuse an already successfully checked matching logic directory")
    parser.add_argument("--core-artifacts", type=Path,
                        help="Reuse matching core.rti/core.rtc/core.contracts and sidecars")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--step-timeout", type=int, default=600)
    return parser.parse_args()


def make_logic(source, work):
    rattle = source / "rattle"
    manifest = (rattle / "bazel/BUILD.bazel").read_text()
    marker = "# A program's verdict"
    if marker not in manifest:
        raise RuntimeError("Unrecognized logic manifest; review the upstream build layout")
    libraries = {}
    folders = {
        "std": "lib", "native": "lib/native", "text": "lib/native-text",
        "reals": "lib/reals", "collections": "port/collections",
        "seplogic": "port/seplogic",
    }
    for label, name in re.findall(
            r'"//(antt:[a-z]+|logic/[\w/]+)": "(\w+)"', manifest.split(marker)[0]):
        libraries[name] = (source / "antt" / folders[name] / "src"
                           if label.startswith("antt:")
                           else rattle / label / "src")
    if "RattleChecker" not in libraries:
        raise RuntimeError("The default proof logic is incomplete")

    # Reproduce the build's renamed call table, checking its locked source hashes.
    table = work / "table/src"
    children = {}
    for line in (rattle / "logic/linux/table/model.lock").read_text().splitlines():
        digest, relative = line.split()
        raw = (source / "x86-model" / relative).read_text()
        if raw.startswith("-- Copyright "):
            lines = raw.splitlines(True)
            for index, text in enumerate(lines):
                if text.startswith(("-- SPDX-License-Identifier: ", "-- Modified by ")):
                    raw = "".join(lines[index + 1:])
                    break
                if not text.startswith("--"):
                    break
        if hashlib.sha256(raw.encode()).hexdigest() != digest:
            raise RuntimeError("Call-table source hash mismatch: " + relative)
        destination = table / relative.split("/", 3)[3]
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(re.sub(r"(?<!\w)X86(?:User)?\.(?=[A-Z])",
                                      "RattleCallTable.", raw))
        parent = table
        for part in destination.relative_to(table).with_suffix("").parts:
            children.setdefault(parent, {})[part] = True
            parent = parent / part
    for parent, names in children.items():
        if not parent.with_suffix(".antt").exists():
            (parent / "Lib.antt").write_text("".join("pub mod " + n + "\n" for n in names))
    libraries["RattleCallTable"] = table

    hashes = work / "logic.hashes"
    options = ["--logic-hashes", str(hashes)]
    with hashes.open("w") as out:
        for name, folder in libraries.items():
            paths = sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*.antt"))
            if "Lib.antt" not in paths:
                raise RuntimeError("Missing logic source: " + name)
            content = b"".join((folder / p).read_bytes() + b"\0" for p in paths)
            digest = hashlib.sha256(len(content).to_bytes(8, "little") + content).hexdigest()
            print(name, digest, *paths, file=out)
            options += ["--logic", name + "=" + str(folder)]
    return options


def core_specs(core):
    result = []
    for path in sorted((core / "specs").rglob("*.antt")):
        result += ["--antt", path.relative_to(core / "specs").as_posix() + "=" + str(path)]
    for path in sorted((core / "lemmas").rglob("*.antt")):
        result += ["--antt", "Lemmas/" + path.relative_to(core / "lemmas").as_posix() + "=" + str(path)]
    for path in sorted((core / "proofs").rglob("*.antt")):
        relative = path.relative_to(core / "proofs")
        if relative.as_posix() == "Impls.antt" or "Impls" in relative.parts[:-1]:
            result += ["--antt", "../" + path.relative_to(core).as_posix() + "=" + str(path)]
    return result


def main():
    args = arguments()
    if args.threads < 1 or args.step_timeout < 1:
        raise ValueError("Thread count and timeout must be positive")
    here = Path(__file__).resolve().parent
    library = here.parents[1]
    source = (args.source_root or library.parents[2]).resolve()
    production = library / "src/lifecycle.rt"
    original = production.read_bytes()
    executable = shutil.which(args.compiler)
    if executable is None:
        raise RuntimeError("Rattle compiler not found: " + args.compiler)
    compiler = str(Path(executable).resolve())
    work = args.work_dir.resolve()
    if work.exists():
        raise RuntimeError("Use a new work directory to avoid stale proof caches")
    work.parent.mkdir(parents=True, exist_ok=True)
    needed = 128 * 1024**2 if args.checked_logic and args.core_artifacts else 2 * 1024**3
    if shutil.disk_usage(work.parent).free < needed:
        raise RuntimeError("Insufficient free space for fresh proof outputs; choose another disk")
    work.mkdir(mode=0o700)
    receipt = {
        "scope": "production_lifecycle_helper_theorem_and_typing_given_core_contracts",
        "core_theorem_checked": False,
        "foreign_contract_axioms_added": False,
        "linked_executable_verdict": False,
        "compiler_sha256": sha256(compiler),
        "verifier_sha256": sha256(__file__),
        "proof_rules_sha256": sha256(here / "Lib.antt"),
        "helper_sha256": hashlib.sha256(original).hexdigest(),
        "reused_checked_logic": args.checked_logic is not None,
        "reused_core_artifacts": args.core_artifacts is not None,
        "steps": [],
    }

    def save():
        (work / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")

    def run(label, words, rejected_goal=None):
        command = [compiler, *map(str, words)]
        log = work / (label + ".log")
        print(json.dumps({"step": label, "status": "running"}), flush=True)
        start = time.monotonic()
        with log.open("w") as out:
            process = subprocess.Popen(command, cwd=work, stdout=out, stderr=subprocess.STDOUT)
            try:
                code = process.wait(timeout=args.step_timeout)
            except subprocess.TimeoutExpired:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                code = "timeout"
        text = log.read_text()
        accepted = code == 0 if rejected_goal is None else (
            code == 1 and rejected_goal in text and
            "has goals that its tactic doesn't prove" in text)
        row = {"name": label, "returncode": code, "expected_rejection": rejected_goal is not None,
               "accepted": accepted, "seconds": round(time.monotonic() - start, 3),
               "command": command, "log": log.name}
        receipt["steps"].append(row)
        save()
        print(json.dumps({k: row[k] for k in ("name", "returncode", "accepted", "seconds")}),
              flush=True)
        if not accepted:
            raise RuntimeError("Unexpected proof result; inspect " + str(log))

    logic = make_logic(source, work)
    receipt["logic_hashes_sha256"] = sha256(work / "logic.hashes")
    checked = args.checked_logic.resolve() if args.checked_logic else work / "checked_logic"
    if args.checked_logic:
        if not checked.is_dir():
            raise RuntimeError("Missing checked logic")
    else:
        run("logic", ["logic", "--crate-name", "child_lifecycle", "--threads", args.threads,
                      "--output", checked, *logic])
    logic += ["--checked-logic", str(checked)]
    core = source / "rattle/library/core"
    deps = args.core_artifacts.resolve() if args.core_artifacts else work / "core"
    if not args.core_artifacts:
        deps.mkdir()
        run("core_interface", ["interface", "--crate-name", "core", "--library-crates", "core",
                               "--output", deps / "core.rti", "--codegen-output", deps / "core.rtc",
                               core / "src/lib.rt"])
        run("core_contracts", ["contracts", "--crate-name", "core", "--library-crates", "core",
                               "--output", deps / "core.contracts", "--threads", args.threads,
                               *logic, *core_specs(core), core / "src/lib.rt"])
    receipt["dependency_hashes"] = {
        name: sha256(deps / name)
        for name in ("core.rti", "core.rtc", "core.contracts",
                     "core.contracts.below", "core.contracts.layouts", "core.contracts.records")
    }

    root_text = '#![targets("x86_64-linux")]\npub mod lifecycle;\n'
    probe = work / "production"
    probe.mkdir()
    (probe / "lib.rt").write_text(root_text)
    (probe / "lifecycle.rt").write_bytes(original)
    if (probe / "lifecycle.rt").read_bytes() != production.read_bytes():
        raise RuntimeError("Production/helper copy differs")
    common = ["--crate-name", "child_lifecycle", "--library-crates", "core",
              "--threads", args.threads,
              "--interface", str(deps / "core.rti"), "--codegen-interface", str(deps / "core.rtc"),
              "--contracts", str(deps / "core.contracts"), *logic]
    proof = ["--antt", "Lib.antt=" + str(here / "Lib.antt")]
    theorem = work / "helpers.theorem"
    typing = work / "helpers.typing"
    run("helper_theorem", ["theorem", *common, "--output", theorem, *proof, probe / "lib.rt"])
    run("helper_typing", ["typing", *common, "--output", typing, theorem])

    mutations = [
        ("broken_gate", "if lost { 2 }", "if lost { 0 }", "lifecycle-observation_gate"),
        ("broken_clear", "*fd = -1;", "*fd = value;", "lifecycle-take_fd"),
        ("broken_wait", "if raw <= 320", "if raw <= 319", "lifecycle-decode_wait"),
        ("broken_exit", "(raw - 1) as u8", "0u8", "lifecycle-decode_wait"),
        ("broken_pid", "if raw == 0 { return 5; }", "if raw == 0 { return 0; }", "lifecycle-spawn_errno"),
        ("broken_stop", "if raw > 4095", "if raw > 4096", "lifecycle-stop_errno"),
        ("broken_lost", "*lost = true;", "*lost = false;", "lifecycle-lose_ownership"),
    ]
    for name, old, new, goal in mutations:
        text = original.decode()
        if text.count(old) != 1:
            raise RuntimeError("Negative-control edit no longer matches exactly: " + name)
        folder = work / name
        folder.mkdir()
        (folder / "lib.rt").write_text(root_text)
        (folder / "lifecycle.rt").write_text(text.replace(old, new))
        run(name, ["theorem", *common, "--output", folder / "rejected.theorem",
                   *proof, folder / "lib.rt"], rejected_goal=goal)

    if production.read_bytes() != original:
        raise RuntimeError("Production source changed during proof checks")
    receipt.update(status="passed", same_production_bytes=True,
                   theorem_sha256=sha256(theorem), typing_sha256=sha256(typing))
    save()
    print(json.dumps({"status": "passed", "receipt": str(work / "receipt.json")}), flush=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        print(str(error), file=sys.stderr)
        raise SystemExit(1)
