#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Validate final C wait/release bytes under explicit libc/ABI assumptions."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
from struct import pack_into, iter_unpack
import subprocess
import sys
import time

sys.dont_write_bytecode = True
from machine import Image, Proof, require

SOURCE_SHA256 = "69a39446eda3df4e14fc53059b2001bb05588e173c7996dc43a1a0a4c2e4cd37"
TARGETS = (("rt_child_release", "entry"), ("rt_child_wait", "entry"),
           ("rt_child_wait", "iteration"))
MUTATIONS = (
    ("release_skips_zero", "rt_child_release", "entry", "85ff79", "85ff7f", "release_dispatch"),
    ("wait_exit_bias", "rt_child_wait", "iteration", "0fb6d68d4201", "0fb6d68d4202", "return_contract"),
    ("wait_signal_bias", "rt_child_wait", "iteration", "0500010000", "0501010000", "return_contract"),
    ("wait_errno_sign", "rt_child_wait", "iteration", "f7d8", "6690", "return_contract"),
    ("wait_wrong_retry_errno", "rt_child_wait", "iteration", "83f804", "83f805", "retry_contract"),
    ("wait_inverted_poll", "rt_child_wait", "entry", "410f95c4", "410f94c4", "loop_invariant"),
    ("wait_wrong_pid_argument", "rt_child_wait", "iteration", "89df", "89d7", "foreign_arguments"),
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def solver_output(query, solver, timeout):
    run = subprocess.run([solver, "-in", "-smt2"], input=query, capture_output=True,
                         text=True, timeout=timeout)
    require(run.returncode == 0 and not run.stderr.strip(), "solver execution failed: " + run.stderr[:1000])
    return run.stdout


def solve(query, solver, timeout):
    stdout = solver_output(query, solver, timeout)
    answers = stdout.split()
    require(answers in (["sat", "unsat"], ["sat", "sat"]),
            "missing, inconsistent or inconclusive solver verdict: " + stdout[:1000])
    return answers, stdout


def interval_union(intervals):
    result = []
    for start, end in sorted(intervals):
        if result and start <= result[-1][1]:
            result[-1][1] = max(result[-1][1], end)
        else:
            result.append([start,end])
    return result


def ranges_json(intervals):
    return [{"start_address":a,"end_address_exclusive":b,"length":b-a}
            for a,b in interval_union(intervals)]


def reachable_instructions(proof, solver, timeout):
    query = proof.reachability_query()
    stdout = solver_output(query,solver,timeout)
    answers = stdout.split()
    addresses = sorted(proof.reached)
    require(len(answers) == len(addresses) and all(a in ("sat","unsat") for a in answers),
            "inconclusive instruction reachability: " + stdout[:1000])
    intervals = [(address,address+proof.instructions[address].size)
                 for address,answer in zip(addresses,answers) if answer == "sat"]
    require(intervals, "no reachable instructions")
    return intervals, query, stdout


def changed_function(image, function, before, after):
    _, body, offset = image.function(function, ".text")
    old, new = bytes.fromhex(before), bytes.fromhex(after)
    require(len(old) == len(new) and body.count(old) == 1, "negative-control anchor changed")
    start = offset + body.index(old)
    data = bytearray(image.raw)
    data[start:start+len(old)] = new
    return bytes(data)


def redirected_wait_import(image):
    proof = Proof(image, "rt_child_wait", "iteration")
    imports = proof.imports
    wait = [(slot, row) for slot, row in imports.slots.items() if row[0] == "waitpid"]
    close = [(slot, row) for slot, row in imports.slots.items() if row[0] == "close"]
    require(len(wait) == len(close) == 1, "missing mutation import")
    section = image.sections[image.names.index(".rela.plt")]
    data = bytearray(image.raw)
    changed = False
    for index, (slot, _, _) in enumerate(iter_unpack("<QQq", image.data(image.names.index(".rela.plt")))):
        if slot == wait[0][0]:
            pack_into("<Q", data, section[4]+24*index+8, close[0][1][2])
            changed = True
    require(changed, "missing wait relocation")
    return bytes(data)


def redirected_loader_table(image):
    proof = Proof(image, "rt_child_wait", "iteration")
    address,offset = proof.imports.dynamic_entries[23]  # DT_JMPREL
    data = bytearray(image.raw)
    pack_into("<Q",data,offset+8,address+24)
    return bytes(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="New directory for queries and receipt")
    parser.add_argument("--negative-controls", action="store_true")
    parser.add_argument("--solver", default=os.environ.get("Z3", "z3"))
    parser.add_argument("--solver-timeout", type=int, default=90)
    args = parser.parse_args()
    require(args.solver_timeout > 0, "timeout must be positive")
    solver = shutil.which(args.solver)
    require(solver is not None, "Z3 executable not found")
    solver = str(Path(solver).resolve())
    out = args.output.resolve()
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    executable = args.executable.resolve()
    raw = executable.read_bytes()
    here = Path(__file__).resolve().parent
    library = here.parents[1]
    source = library / "linux.c"
    input_files = [Path(__file__), here / "machine.py", here.parent / "abi/image.py",
                   source, library / "verification/c_lifecycle/proof_spec.py",
                   library / "verification/c_lifecycle/os_contracts.h"]
    inputs = {str(p): digest(p.read_bytes()) for p in input_files}
    receipt = {
        "schema": 1, "status": "running", "elf_sha256": digest(raw),
        "executable": str(executable), "source_sha256": inputs[str(source)],
        "inputs": inputs, "solver": solver,
        "solver_sha256": digest(Path(solver).read_bytes()),
        "scope": "final x86-64 C wait/release contracts under explicit libc/loader/ABI/private-stack/TLS assumptions",
        "general_compiler_theorem": False, "libc_proved": False, "kernel_proved": False,
        "whole_native_verdict": False, "retry_proof": "cutpoint initiation and one symbolic iteration; partial correctness for arbitrary finite histories",
        "proofs": [], "negative_controls": [],
        "source_relation": "independent implementation of the reviewed source function contracts, bound to the complete source digest; not an automatic C-semantics equivalence proof",
    }
    def save():
        (out / "receipt.json").write_text(json.dumps(receipt, indent=2)+"\n")
    save()
    try:
        require(receipt["source_sha256"] == SOURCE_SHA256,
                "production translation unit changed; review the native contract model")
        version = subprocess.run([solver, "-version"], text=True, capture_output=True, timeout=15)
        require(version.returncode == 0, "solver version probe failed")
        receipt["solver_version"] = version.stdout.strip()
        image = Image(raw)
        exports = ("rt_child_spawn", "rt_child_wait", "rt_child_stop", "rt_child_release")
        sizes = {name: len(image.function(name, ".text")[1]) for name in exports}
        receipt["coverage_counts"] = {
            "denominator": "four exported C bridge functions in this exact ELF; excludes all other Rattle/C/libc/kernel/runtime code",
            "selected_functions": 2, "exported_C_functions": 4,
            "function_fraction_percent": 50.0,
            "selected_symbol_bytes": sizes["rt_child_wait"]+sizes["rt_child_release"],
            "exported_C_symbol_bytes": sum(sizes.values()),
            "symbol_byte_fraction_percent": round(100*(sizes["rt_child_wait"]+sizes["rt_child_release"])/sum(sizes.values()),4),
            "symbol_sizes": sizes,
            "overall_system_proof_percentage": None,
        }
        reached = []
        for function, phase in TARGETS:
            label = function + "_" + phase
            start = time.monotonic()
            proof = Proof(image, function, phase).build()
            query = proof.query()
            (out / (label+".smt2")).write_text(query)
            answers, stdout = solve(query, solver, args.solver_timeout)
            (out / (label+".log")).write_text(stdout)
            require(answers == ["sat","unsat"], "counterexample for " + label)
            intervals, reach_query, reach_stdout = reachable_instructions(proof,solver,args.solver_timeout)
            (out / (label+"_reachability.smt2")).write_text(reach_query)
            (out / (label+"_reachability.log")).write_text(reach_stdout)
            reached.extend(intervals)
            row = {"name": label, "answers": answers, "accepted": answers == ["sat","unsat"],
                   "seconds": round(time.monotonic()-start,3), "query_sha256": digest(query.encode()),
                   "decoded_instructions": len(proof.instructions), "decoded_symbol_bytes": len(proof.code),
                   "function_entry_address":proof.address,"symbol_sha256":digest(proof.code),
                   "reachable_instruction_count":len(intervals),
                   "reachable_instruction_ranges":ranges_json(intervals),
                   "reachable_instruction_bytes":sum(b-a for a,b in interval_union(intervals)),
                   "reachability_query_sha256":digest(reach_query.encode()),
                   "cutpoint": proof.cutpoint, "terminal_paths": len(proof.ends),
                   "obligation_groups": sorted({g for g,_ in proof.goals}),
                   "obligations": len(proof.goals),
                   "resolved_imports": list(proof.imports.resolved.values())}
            if function == "rt_child_wait":
                row["wait_frame"] = {"status_offset_from_entry_rsp":proof.status_offset,
                                     "tls_canary":not proof.plain_frame}
            receipt["proofs"].append(row)
            save()
            print(json.dumps(row),flush=True)
            require(row["accepted"], "counterexample for " + label)
        receipt["coverage_counts"]["selected_reachable_instruction_ranges"] = ranges_json(reached)
        receipt["coverage_counts"]["selected_reachable_instruction_bytes"] = sum(b-a for a,b in interval_union(reached))
        receipt["coverage_counts"]["reachability_basis"] = "satisfiable per-instruction path guards under the explicit model; entry/iteration overlap counted once; padding and unreachable canary failure excluded"
        if args.negative_controls:
            for name,function,phase,before,after,group in MUTATIONS:
                changed = changed_function(image,function,before,after)
                mutant = Proof(Image(changed),function,phase).build()
                query = mutant.query(group=group)
                (out / (name+".smt2")).write_text(query)
                answers,stdout = solve(query,solver,args.solver_timeout)
                (out / (name+".log")).write_text(stdout)
                row = {"name":name,"kind":"semantic_counterexample","property":group,
                       "answers":answers,"accepted":answers == ["sat","sat"],
                       "query_sha256":digest(query.encode()),"mutant_elf_sha256":digest(changed)}
                receipt["negative_controls"].append(row)
                save()
                print(json.dumps(row),flush=True)
                require(row["accepted"], "semantic mutation was not refuted: " + name)
            structural = [
                ("redirected_wait_JUMP_SLOT",redirected_wait_import(image),"rt_child_wait","iteration",
                 "expected one static waitpid call"),
                ("redirected_loader_DT_JMPREL",redirected_loader_table(image),"rt_child_wait","iteration",
                 "loader dynamic tables differ"),
                ("unsupported_release_instruction",changed_function(image,"rt_child_release","85ff","0f0b"),
                 "rt_child_release","entry","unsupported instruction"),
            ]
            for name,changed,function,phase,expected in structural:
                try:
                    Proof(Image(changed),function,phase).build()
                except ValueError as error:
                    require(expected in str(error), "unrelated negative-control rejection: " + str(error))
                    row={"name":name,"kind":"structural_rejection","accepted":True,
                         "reason":str(error),"mutant_elf_sha256":digest(changed)}
                else:
                    raise ValueError("structural mutation accepted: " + name)
                receipt["negative_controls"].append(row)
                save()
                print(json.dumps(row),flush=True)
        require(digest(executable.read_bytes()) == receipt["elf_sha256"], "executable changed during validation")
        require(all(digest(Path(path).read_bytes()) == value for path,value in inputs.items()),
                "validator/source inputs changed during validation")
        require(digest(Path(solver).read_bytes()) == receipt["solver_sha256"], "solver changed during validation")
        receipt.update(status="passed", inputs_unchanged_at_finish=True,
                       negative_controls_executed=args.negative_controls)
        save()
        print(json.dumps({"status":"passed","receipt":str(out/"receipt.json")}),flush=True)
        return 0
    except Exception as error:
        receipt.update(status="failed",error=str(error))
        save()
        print(json.dumps({"status":"failed","error":str(error),"receipt":str(out/"receipt.json")}),flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
