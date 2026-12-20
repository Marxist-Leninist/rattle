#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Generate a WP harness from the current C translation unit."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

HEADER = r"""
typedef unsigned long size_t;
typedef unsigned char uint8_t;
typedef int int32_t;
#define EINVAL 22
#define E2BIG 7
#define ENOMEM 12
#define char uint8_t

/*@ assigns \nothing; ensures 0 <= \result; */
int child_reaping_policy(void);

/*@ logic integer zeros{L}(uint8_t *p, integer t) =
      t <= 0 ? 0 : zeros(p,t-1) + (p[t-1] == 0 ? 1 : 0);
*/

/*@ requires 2 <= count <= 4097;
    requires width == 8;
    requires count * width <= 18446744073709551615;
    assigns \result \from count,width;
    ensures \result == \null ||
      (\valid(\result + (0 .. count - 1)) && \result[count-1] == \null &&
       (\forall integer i; 0 <= i < count ==> \result[i] == \null));
*/
char **calloc(size_t count, size_t width);

/*@ requires \valid(pidfd);
    requires len >= 2 ==> \valid_read(data + (0 .. len - 1));
    requires len >= 2 ==> \initialized(data + (0 .. len - 1));
    requires len >= 2 ==> \separated(pidfd, data + (0 .. len - 1));
    requires len <= 9223372036854775807;
    ensures *pidfd == -1;
    ensures \result == 0 ==> 2 <= len && data[0] == '/' && data[len-1] == 0 &&
                               1 <= zeros(data,len) <= 4096;
*/
"""
FIRST = r"""
    /*@ loop invariant 0 <= i <= len;
        loop invariant 0 <= n <= 4096;
        loop invariant n == zeros(data,i);
        loop invariant i > 0 ==> zeros(data,i-1) == n - (data[i-1] == 0 ? 1 : 0);
        loop invariant \forall integer k; 0 <= k <= i ==> 0 <= zeros(data,k) <= n;
        loop invariant \forall integer k; 0 <= k < i ==> zeros(data,k) <= n - (data[i-1] == 0 ? 1 : 0);
        loop assigns i,n;
        loop variant len-i;
    */
"""
AFTER = r"""
    /*@ assert data[len - 1] == 0; */
    /*@ assert 1 <= n <= 4096; */
    /*@ assert zeros(data,len-1) == n-1; */
    /*@ assert \forall integer k; 0 <= k < len ==> 0 <= zeros(data,k) < n; */
"""
SECOND = r"""
    /*@ loop invariant 0 <= i <= len-1;
        loop invariant 1 <= j <= n;
        loop invariant j == 1 + zeros(data,i);
        loop invariant argv[0] == (char *)data;
        loop invariant argv[n] == \null;
        loop invariant \forall integer k; 1 <= k < j ==>
            argv[k] != \null && \valid_read(argv[k]);
        loop invariant \forall integer t; 0 <= t < i && data[t] == 0 ==>
             1 <= zeros(data,t+1) < j &&
             argv[zeros(data,t+1)] == (char *)(data + t + 1);
        loop assigns i,j,argv[1 .. n-1];
        loop variant len-1-i;
    */
"""
TAIL = r"""
    /*@ assert argv[0] == (char *)data && argv[n] == \null; */
    /*@ assert \forall integer k; 1 <= k < n ==>
            argv[k] != \null && \valid_read(argv[k]); */
    /*@ assert \forall integer t; 0 <= t < len-1 && data[t] == 0 ==>
             1 <= zeros(data,t+1) < n &&
             argv[zeros(data,t+1)] == (char *)(data + t + 1); */
    return 0;
}
"""
BODY = r"""        /*@ assert zeros(data,i+1) == zeros(data,i) + (data[i] == 0 ? 1 : 0); */
        /*@ assert data[i] == 0 ==> j < n; */
"""

PREFIX_SHA256 = "573419a2c156a7a38e1ea9d282d39cf793cdd49dfaec75b46487520eeb4f2f42"


def harness(source):
    start = source.index('int32_t rt_child_spawn(')
    end = source.index('    char *envp[] = { NULL };', start)
    prefix = source[start:end]
    if hashlib.sha256(prefix.encode()).hexdigest() != PREFIX_SHA256:
        raise SystemExit("Spawn prefix changed. Review annotations before updating its digest.")
    for mark, annotation in (
        ('    for (size_t i = 0;', FIRST),
        ('    char **argv = calloc', AFTER),
        ('    for (size_t i = 0, j', SECOND),
        ('        if (data[i] == 0) argv[j++]', BODY),
    ):
        if prefix.count(mark) != 1:
            raise SystemExit("Missing or duplicated annotation site in spawn prefix")
        prefix = prefix.replace(mark, annotation + mark)
    return HEADER + prefix + TAIL


def initialized_harness(s):
    """Supply initialized call results explicitly for WP's optional initialization model."""
    s = s[:s.index('/*@ assigns')] + s[s.index('/*@ logic'):s.index('/*@ requires 2')] + r"""
#define child_reaping_policy() supplied_policy
#define calloc(count,width) supplied_storage

/*@ requires 0 <= supplied_policy;
    requires len >= 2 && 1 <= zeros(data,len) <= 4096 && supplied_storage != \null ==>
      (\valid(supplied_storage + (0 .. zeros(data,len))) &&
       \initialized(supplied_storage + (0 .. zeros(data,len))) &&
       \separated(supplied_storage + (0 .. zeros(data,len)), data + (0 .. len-1), pidfd) &&
       supplied_storage[zeros(data,len)] == \null);
    """ + s[s.index(r'requires \valid(pidfd)'):]
    s = s.replace('int32_t *pidfd) {','int32_t *pidfd, int supplied_policy, char **supplied_storage) {')
    s = s.replace('    char **argv = calloc',r"""    /*@ assert n == zeros(data,len); */
    char **argv = calloc""")
    s = s.replace('        loop invariant argv[n]', r"""        loop invariant \initialized(data + (0 .. len-1));
        loop invariant argv[n]""")
    return s + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs="?",
                        default=Path(__file__).resolve().parents[2] / "linux.c")
    parser.add_argument("--emit-only", action="store_true",
                        help="Print the annotated C harness without running WP")
    parser.add_argument("--initialization", action="store_true",
                        help="Check initialized reads using explicit call-result parameters")
    args = parser.parse_args()
    data = args.source.read_bytes()
    annotated = harness(data.decode())
    if args.initialization:
        annotated = initialized_harness(annotated)
    if args.emit_only:
        print(annotated, end="")
        return
    print("linux.c SHA-256", hashlib.sha256(data).hexdigest())
    print("Spawn prefix SHA-256", PREFIX_SHA256)
    flags = ["frama-c", "-machdep", "x86_64", "-wp", "-wp-rte",
             "-warn-unsigned-overflow", "-wp-prover", "qed,cvc4,z3",
             "-wp-split", "-wp-timeout", "12", "-wp-par", "3",
             "-wp-report-json", "wp.json", "argv.c"]
    if args.initialization:
        flags[5:5] = ["-rte-initialized", "rt_child_spawn"]
    print(" ".join(flags), flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        (folder / "argv.c").write_text(annotated)
        result = subprocess.run(flags, cwd=tmp, env=dict(os.environ, PWD=tmp),
                                stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True)
        print(result.stdout, end="")
        result.check_returncode()
        report = json.loads((folder / "wp.json").read_text())
    goals = re.findall(r"^\[wp\] \[[^\]]+\] Goal (\S+) : Valid\b",
                       result.stdout, re.MULTILINE)
    stats = report["wp:global"]["wp:main"]
    total = stats["total"]
    if total == 0 or len(goals) != total or len(set(goals)) != total or stats.get("valid") != total:
        raise SystemExit("WP did not discharge every distinct proof obligation")
    for required in ("rte_mem_access", "rte_unsigned_overflow", "rte_signed_overflow",
                     "loop_variant", "loop_invariant",
                     "rte_initialization" if args.initialization else "call_calloc_requires"):
        if not any(required in name for name in goals):
            raise SystemExit("Missing obligation family " + required)
    print(f"Verified {total}/{total} individual obligations in the spawn prefix")


if __name__ == "__main__":
    main()
