#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check the production lifecycle helpers with Rattle/AnTT and negative controls.

The default checks helper MIR given core's contracts. Optional core proof modes
also run the library theorem and typing commands on those same contracts.
The C bridge, Linux and linked executable verdict remain separate obligations.
Input checks compare observed bytes at step boundaries. They do not lock files
or detect a concurrent writer that changes and restores them between checks.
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
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


PROVENANCE_VERSION = 1
REQUIRED_PROOF_STEPS = {
    "helper_theorem", "helper_typing",
    "broken_gate", "broken_clear", "broken_wait", "broken_exit",
    "broken_pid", "broken_stop", "broken_lost",
}


def tree_fingerprint(root):
    """Bind relative names and bytes, including the targets of source symlinks.

    Hashes identify the inputs used; they do not establish their correctness.
    Reject cycles and special files rather than silently omitting inputs.
    """
    root = Path(root)
    if not root.is_dir():
        raise RuntimeError("Missing input directory: " + str(root))
    entries = []

    def visit(directory, relative, ancestors):
        resolved = directory.resolve(strict=True)
        if resolved in ancestors:
            raise RuntimeError("Symlink cycle in proof inputs: " + str(directory))
        ancestors = ancestors | {resolved}
        for child in sorted(directory.iterdir(), key=lambda p: p.name):
            name = (relative / child.name).as_posix()
            if child.is_dir():
                entries.append([name, "directory"])
                visit(child, Path(name), ancestors)
            elif child.is_file():
                entries.append([name, "file", sha256(child)])
            else:
                raise RuntimeError("Unsupported proof input: " + str(child))

    visit(root, Path(), set())
    content = json.dumps(entries, separators=(",", ":"), ensure_ascii=True).encode()
    return {"sha256": hashlib.sha256(content).hexdigest(),
            "file_count": sum(row[1] == "file" for row in entries),
            "entry_count": len(entries)}


def logic_inputs(options, manifest):
    """Verify the manifest against the exact current sources named by --logic."""
    folders = {}
    for index, option in enumerate(options):
        if option == "--logic":
            name, path = options[index + 1].split("=", 1)
            if name in folders:
                raise RuntimeError("Duplicate logic library: " + name)
            folders[name] = Path(path)
    recorded = {}
    for line in Path(manifest).read_text().splitlines():
        name, digest, *paths = line.split()
        if name in recorded:
            raise RuntimeError("Duplicate logic manifest entry: " + name)
        recorded[name] = (digest, paths)
    if not folders or set(folders) != set(recorded):
        raise RuntimeError("Logic manifest/library set differs")
    result = {}
    for name, folder in folders.items():
        expected, paths = recorded[name]
        current = sorted(p.relative_to(folder).as_posix()
                         for p in folder.rglob("*.antt"))
        if paths != current or "Lib.antt" not in paths:
            raise RuntimeError("Logic manifest/source list differs: " + name)
        content = b"".join((folder / p).read_bytes() + b"\0" for p in paths)
        actual = hashlib.sha256(len(content).to_bytes(8, "little") + content).hexdigest()
        if actual != expected:
            raise RuntimeError("Logic manifest/source bytes differ: " + name)
        result[name] = {"sha256": actual, "file_count": len(paths)}
    return result


def load_reuse_receipt(path):
    path = Path(path)
    data = path.read_bytes()
    prior = json.loads(data)
    if (not isinstance(prior, dict) or prior.get("status") != "passed"
            or prior.get("same_production_bytes") is not True
            or prior.get("scope") != "production_lifecycle_helper_theorem_and_typing_given_core_contracts"):
        raise RuntimeError("Reuse requires a successful lifecycle proof receipt")
    steps = prior.get("steps")
    if (not isinstance(steps, list) or not steps
            or not all(isinstance(s, dict) and s.get("accepted") is True for s in steps)
            or not REQUIRED_PROOF_STEPS.issubset({s.get("name") for s in steps})):
        raise RuntimeError("Reuse receipt lacks successful proof/control steps")
    provenance = prior.get("dependency_provenance")
    if (not isinstance(provenance, dict)
            or provenance.get("version") != PROVENANCE_VERSION
            or prior.get("proof_inputs_unchanged") is not True):
        raise RuntimeError("Reuse receipt has no complete input provenance; run a fresh baseline")
    return prior, hashlib.sha256(data).hexdigest()


def require_same(label, before, after):
    if before != after:
        raise RuntimeError("Proof input changed or mismatched: " + label)


def check_reuse(prior, *, compiler, manifest, checked_logic=None,
                core_artifacts=None, core_sources=None):
    provenance = prior["dependency_provenance"]
    require_same("reused compiler", prior.get("compiler_sha256"), compiler)
    require_same("reused logic manifest", prior.get("logic_hashes_sha256"), manifest)
    if checked_logic is not None:
        require_same("reused checked logic", provenance.get("checked_logic"), checked_logic)
    if core_artifacts is not None:
        require_same("reused core artifacts", provenance.get("core_artifacts"), core_artifacts)
        require_same("reused core sources", provenance.get("core_sources"), core_sources)


CORE_EXCLUSIONS = (
    "slice-disjoint-unproved",
)


def strict_proof_root(source):
    # AnTT requires child module declarations in the header.
    anchor = b"\npub mod Alignment\n"
    if source.count(anchor) != 1 or b"mod RawAlignment" in source:
        raise RuntimeError("Missing or ambiguous core alignment module header")
    return source.replace(anchor, anchor + b"pub mod RawAlignment\n")


def core_proofs(core, strict_root=None):
    root = core / "proofs"
    paths = sorted(root.rglob("*.antt"))
    if root / "Lib.antt" not in paths:
        raise RuntimeError("Missing core proof root")
    result = []
    for path in paths:
        relative = path.relative_to(root).as_posix()
        source = strict_root if strict_root is not None and relative == "Lib.antt" else path
        result += ["--antt", relative + "=" + str(source)]
    if strict_root is not None:
        overlay = core / "strict/RawAlignment.antt"
        if not overlay.is_file() or (root / "RawAlignment.antt").exists():
            raise RuntimeError("Missing or conflicting strict alignment proofs")
        result += ["--antt", "RawAlignment.antt=" + str(overlay)]
    return result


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
    parser.add_argument("--reuse-receipt", type=Path,
                        help="Successful prior receipt binding every reused dependency")
    parser.add_argument("--core-proof", choices=("contracts", "upstream", "full"),
                        default="contracts",
                        help="Also check core theorem and typing with only the raw slice wrappers excluded "
                             "(upstream), or without any excluded module (full)")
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
    core_mode = getattr(args, "core_proof", "contracts")
    check_core = core_mode != "contracts"
    core_limits = ["--max-type-depth", "2"] if check_core else []
    if args.threads < 1 or args.step_timeout < 1:
        raise ValueError("Thread count and timeout must be positive")
    reusing = args.checked_logic is not None or args.core_artifacts is not None
    if reusing != (args.reuse_receipt is not None):
        raise RuntimeError("Dependency reuse requires --reuse-receipt, and a receipt requires reuse")
    prior, prior_digest = load_reuse_receipt(args.reuse_receipt) if reusing else (None, None)
    here = Path(__file__).resolve().parent
    library = here.parents[1]
    source = (args.source_root or library.parents[2]).resolve()
    core = source / "rattle/library/core"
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
    if check_core:
        needed += 3 * 1024**3
    if shutil.disk_usage(work.parent).free < needed:
        raise RuntimeError("Insufficient free space for fresh proof outputs; choose another disk")
    work.mkdir(mode=0o700)
    receipt = {
        "status": "running",
        "scope": "production_lifecycle_helper_theorem_and_typing_given_core_contracts",
        "core_theorem_checked": False,
        "core_proof_mode": core_mode,
        "core_unexcluded_theorem_checked": False,
        "foreign_contract_axioms_added": False,
        "linked_executable_verdict": False,
        "compiler_sha256": sha256(compiler),
        "verifier_sha256": sha256(__file__),
        "proof_rules_sha256": sha256(here / "Lib.antt"),
        "helper_sha256": hashlib.sha256(original).hexdigest(),
        "reused_checked_logic": args.checked_logic is not None,
        "reused_core_artifacts": args.core_artifacts is not None,
        "input_binding_scope": "before/after byte observations, not an immutable execution snapshot",
        "generated_proof_inputs": {},
        "steps": [],
    }
    if reusing:
        receipt["reuse_receipt"] = {"path": str(args.reuse_receipt.resolve()),
                                    "sha256": prior_digest}

    def core_source_inputs():
        result = {}
        for name in ("src", "specs", "lemmas", "proofs", "strict"):
            path = core / name
            # core_specs also permits absent optional source directories.
            # Bind their absence so an added directory invalidates reuse.
            result[name] = ({"missing": True} if not path.exists() and not path.is_symlink()
                            else tree_fingerprint(path))
        return result

    def fixed_inputs():
        lock = source / "rattle/logic/linux/table/model.lock"
        models = {}
        for line in lock.read_text().splitlines():
            _, relative = line.split()
            models[relative] = sha256(source / "x86-model" / relative)
        return {
            "compiler": sha256(compiler), "verifier": sha256(__file__),
            "proof_rules": sha256(here / "Lib.antt"), "helper": sha256(production),
            "build_manifest": sha256(source / "rattle/bazel/BUILD.bazel"),
            "call_table_lock": sha256(lock), "call_table_sources": models,
            "core_sources": core_source_inputs(),
        }

    initial_inputs = fixed_inputs()
    require_same("initial compiler", receipt["compiler_sha256"], initial_inputs["compiler"])
    require_same("initial proof rules", receipt["proof_rules_sha256"], initial_inputs["proof_rules"])
    require_same("initial verifier", receipt["verifier_sha256"], initial_inputs["verifier"])
    require_same("initial helper", receipt["helper_sha256"], initial_inputs["helper"])
    receipt["proof_input_fingerprints"] = initial_inputs

    def save():
        (work / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")

    generated_inputs = {}

    def stage_proof_input(path, intended):
        relative = path.relative_to(work).as_posix()
        if relative in generated_inputs:
            raise RuntimeError("Duplicate generated proof input: " + relative)
        path.write_bytes(intended)
        generated_inputs[relative] = intended
        receipt["generated_proof_inputs"][relative] = hashlib.sha256(intended).hexdigest()

    def check_generated_inputs():
        for relative, intended in generated_inputs.items():
            if (work / relative).read_bytes() != intended:
                raise RuntimeError("Generated proof input changed: " + relative)

    def run(label, words, rejected_goal=None):
        check_generated_inputs()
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
        check_generated_inputs()
        text = log.read_text()
        accepted = code == 0 if rejected_goal is None else (
            code == 1 and rejected_goal in text and
            "has goals that its tactic doesn't prove" in text)
        row = {"name": label, "returncode": code, "expected_rejection": rejected_goal is not None,
               "accepted": accepted, "seconds": round(time.monotonic() - start, 3),
               "command": command, "log": log.name}
        row["log_sha256"] = sha256(log)
        receipt["steps"].append(row)
        if not accepted:
            receipt.update(status="failed", failed_step=label)
        save()
        print(json.dumps({k: row[k] for k in ("name", "returncode", "accepted", "seconds")}),
              flush=True)
        if not accepted:
            raise RuntimeError("Unexpected proof result; inspect " + str(log))

    logic = make_logic(source, work)
    require_same("sources used to build logic manifest", initial_inputs, fixed_inputs())
    receipt["logic_hashes_sha256"] = sha256(work / "logic.hashes")
    initial_logic = logic_inputs(logic, work / "logic.hashes")
    receipt["logic_source_fingerprints"] = initial_logic
    checked = args.checked_logic.resolve() if args.checked_logic else work / "checked_logic"
    if reusing:
        check_reuse(prior, compiler=receipt["compiler_sha256"],
                    manifest=receipt["logic_hashes_sha256"])
    if args.checked_logic:
        check_reuse(prior, compiler=receipt["compiler_sha256"],
                    manifest=receipt["logic_hashes_sha256"],
                    checked_logic=tree_fingerprint(checked))
    else:
        run("logic", ["logic", "--crate-name", "child_lifecycle", "--threads", args.threads,
                      "--output", checked, *logic])
    checked_fingerprint = tree_fingerprint(checked)
    if checked_fingerprint["file_count"] == 0:
        raise RuntimeError("Checked logic cache is empty")
    logic += ["--checked-logic", str(checked)]
    deps = args.core_artifacts.resolve() if args.core_artifacts else work / "core"
    if not args.core_artifacts:
        deps.mkdir()
        run("core_interface", ["interface", "--crate-name", "core", "--library-crates", "core",
                               "--output", deps / "core.rti", "--codegen-output", deps / "core.rtc",
                               core / "src/lib.rt"])
        run("core_contracts", ["contracts", *core_limits, "--crate-name", "core", "--library-crates", "core",
                               "--output", deps / "core.contracts", "--threads", args.threads,
                               *logic, *core_specs(core), core / "src/lib.rt"])
    receipt["dependency_hashes"] = {
        name: sha256(deps / name)
        for name in ("core.rti", "core.rtc", "core.contracts",
                     "core.contracts.below", "core.contracts.layouts", "core.contracts.records")
    }
    if args.core_artifacts:
        check_reuse(prior, compiler=receipt["compiler_sha256"],
                    manifest=receipt["logic_hashes_sha256"],
                    core_artifacts=receipt["dependency_hashes"],
                    core_sources=initial_inputs["core_sources"])
    receipt["dependency_provenance"] = {
        "version": PROVENANCE_VERSION,
        "checked_logic": checked_fingerprint,
        "core_artifacts": receipt["dependency_hashes"],
        "core_sources": initial_inputs["core_sources"],
    }
    save()

    if check_core:
        excluded = list(CORE_EXCLUSIONS) if core_mode == "upstream" else []
        strict_root = None
        if core_mode == "full":
            strict_root = work / "strict-Lib.antt"
            stage_proof_input(strict_root, strict_proof_root((core / "proofs/Lib.antt").read_bytes()))
        proof_args = core_proofs(core, strict_root)
        receipt["core_proof"] = {
            "selection": core_mode, "excluded_modules": excluded,
            "raw_alignment_overlay": strict_root is not None,
            "sliced": True, "type_depth": 2, "proof_file_count": len(proof_args) // 2,
            "linked_verdict": False,
        }
        save()
        module_options = [word for name in excluded for word in ("--unproved-module", name)]
        core_common = ["--crate-name", "core", "--library-crates", "core",
                       "--threads", args.threads, *logic]
        core_theorem = work / "core.theorem"
        core_typing = work / "core.typing"
        run("core_theorem", ["theorem", *core_common, *core_limits, "--output", core_theorem,
                             "--contracts", deps / "core.contracts", *module_options,
                             *proof_args, "--sliced", "--untracked", core / "src/lib.rt"])
        theorem_digest = sha256(core_theorem)
        run("core_typing", ["typing", *core_common, "--output", core_typing,
                            core_theorem, "--sliced"])
        require_same("core theorem during typing", theorem_digest, sha256(core_theorem))
        receipt["core_proof"].update(theorem_sha256=theorem_digest,
                                     typing_sha256=sha256(core_typing))
        save()

    root_text = '#![targets("x86_64-linux")]\npub mod lifecycle;\n'
    probe = work / "production"
    probe.mkdir()
    stage_proof_input(probe / "lib.rt", root_text.encode())
    stage_proof_input(probe / "lifecycle.rt", original)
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
        stage_proof_input(folder / "lib.rt", root_text.encode())
        stage_proof_input(folder / "lifecycle.rt", text.replace(old, new).encode())
        run(name, ["theorem", *common, "--output", folder / "rejected.theorem",
                   *proof, folder / "lib.rt"], rejected_goal=goal)

    if production.read_bytes() != original:
        raise RuntimeError("Production source changed during proof checks")
    require_same("source/tool inputs during proof", initial_inputs, fixed_inputs())
    require_same("logic manifest during proof", receipt["logic_hashes_sha256"],
                 sha256(work / "logic.hashes"))
    require_same("logic sources during proof", initial_logic,
                 logic_inputs(logic, work / "logic.hashes"))
    require_same("checked logic cache during proof", checked_fingerprint,
                 tree_fingerprint(checked))
    require_same("core artifacts during proof", receipt["dependency_hashes"],
                 {name: sha256(deps / name) for name in receipt["dependency_hashes"]})
    if reusing:
        require_same("reuse receipt during proof", prior_digest, sha256(args.reuse_receipt))
    check_generated_inputs()
    if check_core:
        for artifact in ("theorem", "typing"):
            require_same("final core " + artifact, receipt["core_proof"][artifact + "_sha256"],
                         sha256(work / ("core." + artifact)))
        receipt.update(core_theorem_checked=True,
                       core_unexcluded_theorem_checked=not excluded)
    receipt.update(status="passed", same_production_bytes=True,
                   proof_inputs_unchanged=True,
                   theorem_sha256=sha256(theorem), typing_sha256=sha256(typing))
    save()
    print(json.dumps({"status": "passed", "receipt": str(work / "receipt.json")}), flush=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        print(str(error), file=sys.stderr)
        raise SystemExit(1)
