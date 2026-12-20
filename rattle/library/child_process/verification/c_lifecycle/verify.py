#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Prove selected production C bodies; exit zero only with all goals and controls."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time
sys.dont_write_bytecode = True
import proof_spec as spec

# Extraction deliberately replaces the surrounding translation unit with the
# reviewed proof model. Pin that complete source first: a macro, declaration or
# include outside a function can change its compiled behavior without changing
# the raw body extracted below. Updating this pin requires reviewing that
# correspondence again; --source selects a location, never a new proof scope.
REVIEWED_SOURCE_SHA256 = "69a39446eda3df4e14fc53059b2001bb05588e173c7996dc43a1a0a4c2e4cd37"

def sha(data):
    return hashlib.sha256(data).hexdigest()

def require_reviewed_source(source_bytes):
    actual = sha(source_bytes)
    if actual != REVIEWED_SOURCE_SHA256:
        raise ValueError(
            "Unreviewed production translation unit; review source/model "
            "correspondence before updating REVIEWED_SOURCE_SHA256 "
            f"(expected {REVIEWED_SOURCE_SHA256}, got {actual}).")
    return actual

def run(command, *, timeout, env=None, cwd=None):
    return subprocess.run(command, capture_output=True, text=True,
                          timeout=timeout, env=env, cwd=cwd)

def extract(source, name):
    pattern = re.compile(r"^(?:static )?(?:int|int32_t|void) " +
                         re.escape(name) + r"\([^;]*?\) \{", re.M)
    found = list(pattern.finditer(source))
    if len(found) != 1:
        raise ValueError(f"Expected one definition of {name}, found {len(found)}")
    start = found[0].start()
    # Mask comments and literals without changing character offsets.
    masked = re.sub(r'/\*.*?\*/|//[^\n]*|"(?:\\.|[^"\\])*"|'
                    r"'(?:\\.|[^'\\])*'",
                    lambda m: " " * len(m.group()), source, flags=re.S)
    brace = found[0].end() - 1
    depth = 0
    for i in range(brace, len(source)):
        if masked[i] == "{":
            depth += 1
        elif masked[i] == "}":
            depth -= 1
            if depth == 0:
                return source[start:i+1], source.count("\n", 0, start) + 1
    raise ValueError("Unclosed function: " + name)

def annotate(body, name):
    result = body
    for anchor, annotation in spec.LOOPS.get(name, []) + spec.CUTS.get(name, []):
        if result.count(anchor) != 1:
            raise ValueError(f"Loop anchor mismatch in {name}: {anchor!r}")
        result = result.replace(anchor, annotation + "\n" + anchor, 1)
    # The only inserted text is ACSL comments; stripping exactly those comments
    # must recover every original byte of this function.
    recovered = re.sub(r"/\*@.*?\*/\n", "", result, flags=re.S)
    if recovered != body:
        raise ValueError("Production body correspondence failed: " + name)
    return spec.CONTRACTS[name] + "\n" + result

def linux_constants(cc, out):
    names = ["EINVAL", "EINTR", "ESRCH", "ENOTSUP", "SIGCHLD",
             "SA_NOCLDWAIT", "SIGKILL", "SIGTERM", "WEXITED",
             "WNOHANG", "WNOWAIT", "P_PIDFD"]
    preamble = "#define _GNU_SOURCE\n#include <errno.h>\n#include <signal.h>\n" \
               "#include <sys/wait.h>\n#include <stdint.h>\n#include <stdio.h>\n"
    probe = preamble + "int main(void) {\n"
    for n in names:
        probe += f'printf("#define {n} %ld\\n", (long)({n}));\n'
    probe += 'printf("/* ABI int=%zu long=%zu pid_t=%zu id_t=%zu int32_t=%zu */\\n",' \
             'sizeof(int),sizeof(long),sizeof(pid_t),sizeof(id_t),sizeof(int32_t));\n' \
             'return !(sizeof(int)==4 && sizeof(long)==8 && sizeof(pid_t)==4 && ' \
             'sizeof(id_t)==4 && sizeof(int32_t)==4); }\n'
    probe_path = out / "linux_abi_probe.c"
    probe_path.write_text(probe)
    binary = out / "linux_abi_probe"
    q = run(cc + ["-std=c11", "-Wall", "-Wextra", "-Werror",
                  str(probe_path), "-o", str(binary)], timeout=30)
    if q.returncode:
        raise ValueError("Linux ABI probe build failed: " + q.stderr)
    q = run([str(binary)], timeout=10)
    if q.returncode:
        raise ValueError("This proof requires the documented Linux LP64 ABI.")
    macros = subprocess.run(cc + ["-dM", "-E", "-x", "c", "-"],
                            input=preamble, capture_output=True, text=True,
                            timeout=15, check=True).stdout
    definitions = {}
    for line in macros.splitlines():
        m = re.match(r"#define ([A-Za-z_]\w*)(.*)", line)
        if m:
            definitions[m[1]] = line
    todo = ["WIFEXITED", "WEXITSTATUS", "WIFSIGNALED", "WTERMSIG"]
    selected = {}
    while todo:
        n = todo.pop()
        if n in selected:
            continue
        if n not in definitions:
            raise ValueError("Missing host wait macro " + n)
        line = definitions[n]
        selected[n] = line
        rhs = line[len("#define " + n):]
        todo.extend(t for t in re.findall(r"\b[A-Za-z_]\w*\b", rhs)
                    if t in definitions and t not in selected)
    text = "// Generated from the target's actual Linux headers.\n" + q.stdout
    text += "\n".join(selected[n] for n in sorted(selected)) + "\n"
    constants = out / "linux_constants.h"
    constants.write_text(text)
    # Re-preprocess the proof header independently and require exact equality
    # of every target wait-macro definition, including transitive helpers.
    model_input = '#include <stdint.h>\n#include "' + str(constants) + '"\n'
    model_macros = subprocess.run(cc + ["-dM", "-E", "-x", "c", "-"],
                                 input=model_input, capture_output=True, text=True,
                                 timeout=15, check=True).stdout
    model_lines = {}
    for line in model_macros.splitlines():
        m = re.match(r"#define ([A-Za-z_]\w*)(.*)", line)
        if m:
            model_lines[m[1]] = line
    for name, definition in selected.items():
        if model_lines.get(name) != definition:
            raise ValueError("Wait-macro byte correspondence failed: " + name)
    expression_probe = model_input + r"""
_Static_assert(WIFSIGNALED(0) == 0, "zero is not signalled");
_Static_assert(WIFSIGNALED(1) != 0, "signal one");
_Static_assert(WIFSIGNALED(127) == 0, "stopped marker");
_Static_assert(WIFEXITED(0) != 0, "zero is exited");
_Static_assert(WEXITSTATUS(0xff00) == 255, "exit-byte extraction");
_Static_assert(WTERMSIG(0xfffe) == 126, "signal-bit extraction");
"""
    expression_path = out / "macro_expression_probe.c"
    expression_path.write_text(expression_probe)
    expression_check = run(cc + ["-std=c11", "-Wall", "-Wextra", "-Werror", "-c",
                                 str(expression_path), "-o",
                                 str(out / "macro_expression_probe.o")], timeout=30)
    if expression_check.returncode:
        raise ValueError("Wait-macro expression probe failed: " + expression_check.stderr)
    return {"abi": q.stdout, "wait_macros": selected,
            "macro_definitions_match_host_bytes": True,
            "macro_constant_expression_checks": 6,
            "constants_sha256": sha(text.encode())}

def stats(report):
    aggregate = report["wp:global"]["wp:main"]
    goals = []
    for function, entries in report["wp:functions"].items():
        for name, result in entries.items():
            if name == "wp:section":
                continue
            s = result.get("wp:main")
            if s is not None:
                goals.append({"function": function, "name": name, **s})
    return aggregate, goals

def accepted(s):
    return (s.get("total", 0) > 0 and s.get("valid", 0) == s["total"] and
            all(s.get(k, 0) == 0 for k in
                ["unknown", "invalid", "timeout", "failed", "unproved", "cached"]))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--frama-command", default='["frama-c"]',
                        help="JSON argv prefix; external wrappers are permitted.")
    parser.add_argument("--cc", default="gcc")
    parser.add_argument("--prover", default="tip,z3,z3-nobv")
    parser.add_argument("--goal-timeout", type=int, default=10)
    parser.add_argument("--wall-timeout", type=int, default=240)
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    source_path = (args.source or here.parent.parent / "linux.c").resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    command = json.loads(args.frama_command)
    if not isinstance(command, list) or not command or not all(
            isinstance(x, str) for x in command):
        raise ValueError("--frama-command must be a nonempty JSON string array")
    if args.goal_timeout <= 0 or args.wall_timeout <= 0:
        raise ValueError("Timeouts must be positive.")
    source_bytes = source_path.read_bytes()
    source_hash = sha(source_bytes)
    receipt = {
        "schema": 1, "accepted": False,
        "scope": "direct-source C partial correctness under explicit OS contracts",
        "source": str(source_path), "source_sha256": source_hash,
        "reviewed_source_sha256": REVIEWED_SOURCE_SHA256,
        "reviewed_source_checked_at_start": False,
        "reviewed_source_checked_at_finish": False,
        "functions": {}, "runs": [], "trusted_contracts": "TRUSTED_CONTRACTS.md",
        "proof_tool_command": command, "home_changed": False,
        "complete_library_proof": False,
        "selected_functions": list(spec.FUNCTIONS),
        "wait_included": True,
    }
    receipt_path = out / "receipt.json"
    def save():
        receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True)+"\n")
    save()
    try:
        require_reviewed_source(source_bytes)
        receipt["reviewed_source_checked_at_start"] = True
        source = source_bytes.decode("utf-8")
        receipt["host_model"] = linux_constants(shlex.split(args.cc), out)
        bodies = {}
        for name in spec.FUNCTIONS:
            body, line = extract(source, name)
            bodies[name] = body
            annotate(body, name)
            receipt["functions"][name] = {
                "source_line": line, "body_sha256": sha(body.encode()),
                "verbatim_after_removing_inserted_ACSL": True,
                "selected_for_proof": name in receipt["selected_functions"],
            }
        for filename in ["os_contracts.h", "proof_spec.py", "verify.py",
                         "TRUSTED_CONTRACTS.md"]:
            p = here / filename
            if p.is_file():
                receipt.setdefault("verification_files", {})[filename] = sha(p.read_bytes())
        for script in sorted((here / "scripts").glob("*.json")):
            receipt.setdefault("verification_files", {})["scripts/"+script.name] = sha(script.read_bytes())
        (out / "os_contracts.h").write_bytes((here / "os_contracts.h").read_bytes())
        version = run(command + ["-version"], timeout=15)
        if version.returncode:
            raise ValueError("Frama-C version check failed: " + version.stderr)
        receipt["frama_c_version"] = version.stdout.strip()
        (out / "production_snapshot.c").write_bytes(source_bytes)

        def check(label, changed=None, selected=None, properties=None):
            work = out / label
            work.mkdir()
            script_directory = work / "session" / "script"
            script_directory.mkdir(parents=True)
            for seed in sorted((here / "scripts").glob("*.json")):
                # These are checked tactic applications, never saved verdicts.
                seed_text = seed.read_text()
                seed_data = json.loads(seed_text)
                if '"verdict"' in seed_text or '"prover"' in seed_text:
                    raise ValueError("A seed script may not contain cached prover results")
                (script_directory / seed.name).write_text(seed_text)
            c = '#include "../os_contracts.h"\n\n' + spec.PREAMBLE
            for name in spec.FUNCTIONS:
                body = changed.get(name, bodies[name]) if changed else bodies[name]
                c += annotate(body, name) + "\n\n"
            c_path = work / "lifecycle.c"
            c_path.write_text(c)
            report_path = work / "wp.json"
            functions = list(selected or spec.FUNCTIONS)
            invocation = command + [
                str(c_path), "-machdep", "x86_64", "-wp", "-wp-rte",
                "-wp-check-memory-model", "-wp-auto", "wp:split,wp:bitrange,wp:bitshift", "-wp-fct", ",".join(functions), "-wp-prover", args.prover,
                "-wp-timeout", str(args.goal_timeout), "-wp-par", "2",
                "-wp-cache", "none", "-wp-no-cache-env",
                "-wp-out", str(work / "obligations"),
                "-wp-session", str(work / "session"),
                "-wp-report-json", str(report_path),
            ]
            if properties is not None:
                invocation += ["-wp-prop", properties]
            start = time.monotonic()
            q = run(invocation, timeout=args.wall_timeout, cwd=work)
            (work / "stdout.log").write_text(q.stdout)
            (work / "stderr.log").write_text(q.stderr)
            record = {"label": label, "command": invocation,
                      "returncode": q.returncode,
                      "seconds": round(time.monotonic()-start, 3),
                      "generated_source_sha256": sha(c.encode()),
                      "report": str(report_path), "all_goals_valid": False}
            receipt["runs"].append(record)
            if q.returncode or not report_path.is_file():
                save()
                raise ValueError(f"{label}: proof tool failed; inspect {work}")
            report = json.loads(report_path.read_text())
            aggregate, goals = stats(report)
            present = {g["function"] for g in goals}
            if present != set(functions):
                raise ValueError(f"{label}: incomplete goal coverage {present!r}")
            record["totals"] = aggregate
            record["failed_goals"] = [g for g in goals if not accepted(g)]
            record["all_goals_valid"] = accepted(aggregate) and not record["failed_goals"]
            record["report_sha256"] = sha(report_path.read_bytes())
            save()
            print(json.dumps({"label": label, "totals": aggregate,
                              "all_goals_valid": record["all_goals_valid"]}), flush=True)
            return record

        positive = check("production", selected=receipt["selected_functions"])
        if not positive["all_goals_valid"]:
            raise ValueError("Production proof has open obligations.")
        for label, (name, old, new, required_failure) in spec.MUTATIONS.items():
            if name not in receipt["selected_functions"]:
                continue
            if bodies[name].count(old) != 1:
                raise ValueError(f"Mutation anchor mismatch: {label}")
            mutant = bodies[name].replace(old, new, 1)
            if mutant == bodies[name]:
                raise ValueError("No-op mutation: " + label)
            property_filter = ("confirmed_live_child" if
                               label == "confirmation_error_guard_removed" else "@ensures")
            record = check(label, changed={name: mutant}, selected=[name],
                           properties=property_filter)
            record["negative_control_property_filter"] = property_filter
            record["mutation"] = {"function": name, "old": old, "new": new,
                                  "mutant_body_sha256": sha(mutant.encode())}
            if record["all_goals_valid"] or not any(
                    required_failure in g["name"] for g in record["failed_goals"]):
                raise ValueError(f"{label}: expected semantic obligation did not fail")
            record["negative_control_passed"] = True
            save()
        for name, digest in receipt["verification_files"].items():
            if sha((here / name).read_bytes()) != digest:
                raise ValueError("Verification file changed during run: " + name)
        final_source_bytes = source_path.read_bytes()
        require_reviewed_source(final_source_bytes)
        if final_source_bytes != source_bytes:
            raise ValueError("Production source changed during verification.")
        receipt["reviewed_source_checked_at_finish"] = True
        receipt["accepted"] = True
        receipt["source_unchanged_at_finish"] = True
        save()
        print(json.dumps({"accepted": True, "receipt": str(receipt_path)}))
        return 0
    except Exception as e:
        receipt["error"] = str(e)
        save()
        print(str(e), file=sys.stderr)
        return 1

if __name__ == "__main__":
    sys.exit(main())
