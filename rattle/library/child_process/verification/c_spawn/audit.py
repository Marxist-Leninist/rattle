#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Audit the published integrated spawn WP proof, without adding a second model."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import runpy
import shlex
import subprocess
import time

PINNED = {
    "linux.c": "69a39446eda3df4e14fc53059b2001bb05588e173c7996dc43a1a0a4c2e4cd37",
    "verification/argv/check.py": "7c4616685823ff9a411517826c34d0ed996b4aac387b1f31fa9205d739c5459a",
    "verification/control/check.py": "c02d893a28435a1db5a19b30339f206a3e5a039521d4ae538c49d33d1e1446b7",
    "verification/spawn/check.py": "5d57830825311b7935479309aa7af15813474d01f015dc5ac622c51ebb0eb54b",
    "verification/spawn/contracts.h": "ba540e4f3cde85f28e83f4ce9a46d88eed59ceaf8b09fd7c7bf97ad323269909",
}
COMMENTS = re.compile(r'/\*.*?\*/|//[^\n]*|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'', re.S)
TOKEN = re.compile(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|[A-Za-z_][A-Za-z_0-9]*|0[xX][0-9a-fA-F]+[uUlL]*|[0-9]+[uUlL]*|>>=|<<=|\.\.\.|->|\+\+|--|&&|\|\||==|!=|<=|>=|<<|>>|\+=|-=|\*=|/=|%=|&=|\|=|\^=|[^\s]')


def digest(data):
    return hashlib.sha256(data).hexdigest()


def tokens(text):
    clean = COMMENTS.sub(lambda m: " " if m.group().startswith(("/*", "//")) else m.group(), text)
    return TOKEN.findall(clean)


def body(source):
    start = source.index("int32_t rt_child_spawn(")
    brace = source.index("{", start)
    masked = COMMENTS.sub(lambda m: " " * len(m.group()), source)
    depth = 0
    for end in range(brace, len(masked)):
        if masked[end] == "{":
            depth += 1
        elif masked[end] == "}":
            depth -= 1
            if depth == 0:
                return source[start:brace], source[brace:end + 1]
    raise ValueError("Unclosed spawn function")


def valid(stats):
    return (isinstance(stats, dict) and stats.get("total", 0) > 0
            and stats.get("valid", 0) == stats["total"]
            and all(stats.get(k, 0) == 0 for k in
                    ("unknown", "invalid", "timeout", "failed", "unproved", "cached")))


def report_stats(report):
    aggregate = report["wp:global"]["wp:main"]
    goals = []
    for function, entries in report["wp:functions"].items():
        for name, entry in entries.items():
            if name == "wp:section":
                continue
            stats = entry.get("wp:main")
            if stats is not None:
                goals.append({"function": function, "name": name, **stats})
    return aggregate, goals


def host_abi_check(cc):
    source = """#define _GNU_SOURCE
#include <stdint.h>
#include <stddef.h>
#include <limits.h>
#include <errno.h>
#include <signal.h>
#include <spawn.h>
#include <sys/types.h>
_Static_assert(sizeof(int)==4 && sizeof(int32_t)==4 && sizeof(pid_t)==4, "int ABI");
_Static_assert(sizeof(void*)==8 && sizeof(size_t)==8 && sizeof(long)==8, "pointer ABI");
_Static_assert(CHAR_BIT==8 && EINVAL==22 && E2BIG==7 && ENOMEM==12, "input constants");
_Static_assert(SIGPIPE==13 && SIGINT==2 && SIGTERM==15, "signal constants");
_Static_assert(POSIX_SPAWN_SETSIGDEF==4 && POSIX_SPAWN_SETSIGMASK==8, "spawn flags");
"""
    p = subprocess.run(shlex.split(cc) + ["-std=c11", "-fsyntax-only", "-x", "c", "-"],
                       input=source, text=True, capture_output=True, timeout=20)
    if p.returncode:
        raise ValueError("Host ABI/constants do not match the published model: " + p.stderr[:1000])
    return digest(source.encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output", type=Path, required=True, help="New, isolated output directory; use /run on SG")
    parser.add_argument("--frama-command", default="frama-c")
    parser.add_argument("--why3-config")
    parser.add_argument("--prover", default="qed,cvc4,z3")
    parser.add_argument("--goal-timeout", type=int, default=60)
    parser.add_argument("--mutation-goal-timeout", type=int, default=5,
                        help="Bounded effort for the deliberately false cleanup control")
    parser.add_argument("--wall-timeout", type=int, default=600)
    parser.add_argument("--cc", default="cc")
    args = parser.parse_args()
    root, out = args.root.resolve(), args.output.resolve()
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    receipt = {"schema": 1, "accepted": False,
               "scope": "conditional integrated spawn control-flow proof under the published allocator-result/POSIX models",
               "root": str(root), "runs": [], "dependencies": PINNED,
               "source_sha256": PINNED["linux.c"], "runner_sha256": digest(Path(__file__).read_bytes())}
    receipt_path = out / "receipt.json"
    before_home = os.environ.get("HOME")
    env = os.environ.copy()
    if args.why3_config:
        env["WHY3CONFIG"] = args.why3_config

    def save():
        receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")

    def check_dependencies():
        for name, wanted in PINNED.items():
            if digest((root / name).read_bytes()) != wanted:
                raise ValueError("Pinned dependency changed; review the proof before updating: " + name)

    try:
        check_dependencies()
        receipt["host_abi_check_sha256"] = host_abi_check(args.cc)
        published = runpy.run_path(str(root / "verification/spawn/check.py"))
        generated = published["generate"]()
        signature, actual_body = body((root / "linux.c").read_text())
        model_signature, model_body = body(generated)
        expected_signature = signature.replace("int32_t *pidfd)", "int32_t *pidfd, int supplied_policy, char **supplied_storage)")
        if tokens(expected_signature) != tokens(model_signature):
            raise ValueError("Unexpected signature substitution")
        if tokens(actual_body) != tokens(model_body):
            raise ValueError("Production C statements differ from the integrated proof")
        substitutions = ["#define char uint8_t", "#define child_reaping_policy() supplied_policy",
                         "#define calloc(count,width) supplied_storage"]
        if any(generated.count(item) != 1 for item in substitutions):
            raise ValueError("Unexpected supplied-result/byte-type substitutions")
        receipt["correspondence"] = {
            "production_body_sha256": digest(actual_body.encode()),
            "same_C_body_tokens_after_removing_comments": True,
            "body_token_sha256": digest(json.dumps(tokens(actual_body)).encode()),
            "extra_parameters": ["int supplied_policy", "char **supplied_storage"],
            "documented_preprocessor_substitutions": substitutions,
            "ghost_acquisition_markers": generated.count("ghost acquired = 1;")}
        if receipt["correspondence"]["ghost_acquisition_markers"] != 1:
            raise ValueError("Missing or duplicate acquisition marker")
        version = subprocess.run(shlex.split(args.frama_command) + ["-version"],
                                 capture_output=True, text=True, env=env, timeout=20)
        if version.returncode:
            raise ValueError("Frama-C version probe failed")
        receipt["frama_c_version"] = version.stdout.strip()
        save()

        def check(label, source, *, mutation=False):
            work = out / label
            work.mkdir()
            c = work / "spawn.c"
            c.write_text(source)
            report_path = work / "wp.json"
            command = shlex.split(args.frama_command) + [
                str(c), "-machdep", "x86_64", "-wp", "-wp-rte",
                "-warn-unsigned-overflow", "-wp-fct", "rt_child_spawn",
                "-wp-prover", args.prover, "-wp-split", "-wp-timeout",
                str(args.mutation_goal_timeout if mutation else args.goal_timeout),
                "-wp-par", "3", "-wp-cache", "none", "-wp-no-cache-env",
                "-wp-out", str(work / "obligations"), "-wp-report-json", str(report_path)]
            if mutation:
                command += ["-wp-prop", "@ensures"]
            start = time.monotonic()
            p = subprocess.run(command, cwd=work, env=env, capture_output=True, text=True,
                               timeout=args.wall_timeout)
            (work / "stdout.log").write_text(p.stdout)
            (work / "stderr.log").write_text(p.stderr)
            record = {"label": label, "command": command, "returncode": p.returncode,
                      "seconds": round(time.monotonic() - start, 3),
                      "generated_source_sha256": digest(source.encode()), "all_goals_valid": False}
            receipt["runs"].append(record)
            if p.returncode or not report_path.is_file():
                save()
                raise ValueError(label + ": prover execution/report failed")
            aggregate, goals = report_stats(json.loads(report_path.read_text()))
            if not goals or {g["function"] for g in goals} != {"rt_child_spawn"}:
                raise ValueError(label + ": empty or unexpected function coverage")
            verified = re.findall(r"^\[wp\] \[[^\]]+\] Goal (\S+) : Valid\b", p.stdout, re.M)
            record.update(totals=aggregate, goal_records=goals,
                          distinct_valid_stdout_goals=len(set(verified)),
                          failed_goals=[g for g in goals if not valid(g)],
                          report_sha256=digest(report_path.read_bytes()))
            record["all_goals_valid"] = (valid(aggregate) and not record["failed_goals"]
                                         and len(verified) == len(set(verified)) == aggregate["total"])
            save()
            print(json.dumps({"label": label, "totals": aggregate,
                              "all_goals_valid": record["all_goals_valid"]}), flush=True)
            return record

        positive = check("production", generated)
        if not positive["all_goals_valid"]:
            raise ValueError("Published integrated proof has an open or unaccounted obligation")
        if generated.count("    free(argv);") != 1:
            raise ValueError("Cleanup mutation anchor changed")
        release_ensures = [s.strip() for s in published["POST"].split("ensures")[1:]]
        release_index = next(i + 1 for i, text in enumerate(release_ensures)
                             if text.startswith("released == acquired;"))
        required_name = "rt_child_spawn_ensures_" + str(release_index)
        mutant = generated.replace("    free(argv);", "    /* audit negative control: omitted free */", 1)
        negative = check("free_removed", mutant, mutation=True)
        if negative["all_goals_valid"] or not any(g["name"] == required_name
                                                  for g in negative["failed_goals"]):
            raise ValueError("Cleanup mutation did not fail its intended release postcondition")
        negative["negative_control_passed"] = True
        negative["required_failed_goal"] = required_name
        check_dependencies()
        receipt.update(accepted=True, dependencies_unchanged_at_finish=True,
                       home_changed=os.environ.get("HOME") != before_home)
        save()
        print(json.dumps({"accepted": True, "receipt": str(receipt_path)}), flush=True)
        return 0
    except Exception as exc:
        receipt["error"] = str(exc)
        save()
        print(json.dumps({"accepted": False, "error": str(exc), "receipt": str(receipt_path)}), flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
