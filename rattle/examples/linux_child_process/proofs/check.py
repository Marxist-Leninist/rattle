#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Verify the example's C bridge using Frama-C WP and the real function body."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import re
import subprocess
import tempfile

SOURCE_HASH = "64fae948ceaf0025aa2a6e66092fb0ccc2f88d79e9e8fb719612d3bfd642bd24"

MODEL = r"""
typedef int pid_t;
typedef struct { int initialized; } posix_spawn_file_actions_t;
#define NULL ((void *)0)
#define EINTR 4
#define EIO 5
#define EINVAL 22
#define errno model_errno

/* Linux wait encoding for nonnegative 16-bit status words. */
#define WIFEXITED(s) ((s) % 128 == 0)
#define WEXITSTATUS(s) ((s) / 256)
#define WIFSIGNALED(s) ((s) % 128 > 0 && (s) % 128 < 127)
#define WTERMSIG(s) ((s) % 128)

/* Phase 0 is entry. Positive phases 1 through 4 mean initialized, configured,
 * spawned and destroyed after success. Negative phases -1 through -3 mark
 * failures in the first three calls. Destruction maps -2 to -4 and -3 to -5. */
int phase, failure_code, spawned_pid, model_errno, waited, word;
const char *const *original;

/*@ predicate string_ok{L}(char *s) =
      \exists integer n; 0 <= n && \valid_read(s + (0 .. n)) &&
          \initialized(s + (0 .. n)) && s[n] == 0;
    predicate vector_ok{L}(char **v) =
      \exists integer n; 0 <= n && \valid_read(v + (0 .. n)) &&
          \initialized(v + (0 .. n)) && v[n] == \null &&
          (\forall integer k; 0 <= k < n ==> v[k] != \null && string_ok(v[k]));
*/

/*@ requires phase == 0 && \valid(a);
    assigns phase, failure_code, a->initialized;
    ensures 0 <= \result <= 4095;
    ensures \result == 0 ==> phase == 1 && a->initialized == 1;
    ensures \result != 0 ==> phase == -1 && failure_code == \result;
*/
int posix_spawn_file_actions_init(posix_spawn_file_actions_t *a);

/*@ requires phase == 1 && \valid(a) && a->initialized == 1 && first == 3;
    assigns phase, failure_code;
    ensures 0 <= \result <= 4095;
    ensures \result == 0 ==> phase == 2;
    ensures \result != 0 ==> phase == -2 && failure_code == \result;
*/
int posix_spawn_file_actions_addclosefrom_np(posix_spawn_file_actions_t *a, int first);

/*@ requires phase == 2 && \valid_read(a) && a->initialized == 1;
    requires attr == \null && \valid(child);
    requires argv == original && vector_ok(argv);
    requires path == argv[0] && path[0] == '/';
    requires \valid_read(env) && env[0] == \null;
    assigns phase, failure_code, spawned_pid, *child;
    ensures 0 <= \result <= 4095;
    ensures \result == 0 ==> phase == 3 && *child == spawned_pid && spawned_pid > 0;
    ensures \result != 0 ==> phase == -3 && failure_code == \result;
*/
int posix_spawn(pid_t *child, const char *path, const posix_spawn_file_actions_t *a,
                void *attr, char *const *argv, char *const *env);

/*@ requires \valid(a) && a->initialized == 1;
    requires phase == -2 || phase == -3 || phase == 3;
    assigns phase, a->initialized;
    ensures phase == (\old(phase) == 3 ? 4 : \old(phase) - 2);
    ensures a->initialized == 0 && \result == 0;
*/
int posix_spawn_file_actions_destroy(posix_spawn_file_actions_t *a);

/*@ requires phase == 4 && child == spawned_pid && child > 0;
    requires \valid(status) && options == 0;
    assigns *status, errno, waited, word;
    ensures \result == waited && (\result == -1 || \result == child);
    ensures \result == -1 ==> 1 <= errno <= 4095;
    ensures \result > 0 ==> *status == word && 0 <= word <= 65535;
*/
pid_t waitpid(pid_t child, int *status, int options);

/*@ requires phase == 0 && argv == original;
    requires argv != \null ==> vector_ok(argv) && \valid_read(argv);
    requires argv != \null && argv[0] != \null ==> \valid_read(argv[0]);
    assigns phase, failure_code, spawned_pid, errno, waited, word;
    ensures phase == 0 || phase == -1 || phase == -4 || phase == -5 || phase == 4;
    ensures phase == 0 <==> (argv == \null || argv[0] == \null || argv[0][0] != '/');
    ensures phase == 0 ==> \result == -EINVAL;
    ensures phase < 0 ==> \result == -failure_code && 1 <= failure_code <= 4095;
    ensures phase == 4 ==> spawned_pid > 0 && (waited == -1 || waited == spawned_pid);
    ensures phase == 4 && waited == -1 ==> errno != EINTR && \result == -errno;
    ensures phase == 4 && waited > 0 && word % 128 == 0 ==> \result == word / 256;
    ensures phase == 4 && waited > 0 && 0 < word % 128 < 127 ==> \result == 256 + word % 128;
    ensures phase == 4 && waited > 0 && word % 128 == 127 ==> \result == -EIO;
    ensures -4095 <= \result <= 382;
*/
"""
LOOP = """    /*@ loop assigns result, status, errno, waited, word; */
"""


def generate(path):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != SOURCE_HASH:
        raise SystemExit("Review the bridge and model before changing the source digest.")
    source = data.decode()
    body = source[source.index("int sg_run_wait_linux("):]
    if body.count("    do {") != 1:
        raise SystemExit("Missing or ambiguous wait loop")
    return MODEL + body.replace("    do {", LOOP + "    do {")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs="?",
                        default=Path(__file__).resolve().parents[1] / "process_linux.c")
    parser.add_argument("--emit-only", action="store_true")
    args = parser.parse_args()
    code = generate(args.source)
    if args.emit_only:
        print(code, end="")
        return
    flags = ["frama-c", "-machdep", "x86_64", "-wp", "-wp-rte", "-warn-unsigned-overflow",
             "-wp-prover", "qed,cvc4,z3", "-wp-split", "-wp-timeout", "12",
             "-wp-par", "3", "-wp-report-json", "wp.json", "bridge.c"]
    print("process_linux.c SHA-256", SOURCE_HASH)
    print(" ".join(flags), flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        Path(tmp, "bridge.c").write_text(code)
        p = subprocess.run(flags, cwd=tmp, env=dict(os.environ, PWD=tmp),
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        print(p.stdout, end="")
        p.check_returncode()
        report = json.loads(Path(tmp, "wp.json").read_text())
    goals = re.findall(r"^\[wp\] \[[^\]]+\] Goal (\S+) : Valid\b", p.stdout, re.MULTILINE)
    stats = report["wp:global"]["wp:main"]
    count = stats["total"]
    if not count or len(goals) != count or len(set(goals)) != count or stats.get("valid") != count:
        raise SystemExit("Unproved, missing, or duplicate proof obligations")
    for family in ("rte_mem_access", "rte_signed_overflow", "loop_assigns",
                   "call_posix_spawn", "call_waitpid", "ensures"):
        if not any(family in goal for goal in goals):
            raise SystemExit("Missing verification checks for " + family)
    print(f"Verified {count}/{count} obligations for sg_run_wait_linux")


if __name__ == "__main__":
    main()
