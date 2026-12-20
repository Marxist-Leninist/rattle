#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""One translation unit for the two scans, process setup and cleanup."""
from pathlib import Path
import hashlib
import json
import os
import runpy
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ARGV = runpy.run_path(str(HERE.parent / "argv" / "check.py"))
CONTROL = runpy.run_path(str(HERE.parent / "control" / "check.py"))
PRE = r"""/*@ requires acquired == 0 && phase == 0 && released == 0 && failure == 0 && spawned == 0;
    requires owned == supplied_storage && program == data;
    requires \separated(pidfd, &phase, &released, &failure, &spawned, &handle);
    requires 0 <= supplied_policy <= 4095;"""
POST = r"""    ensures phase == 0;
    ensures \result != 0 && \result >= -4095;
    ensures \result < 0 ==> *pidfd == -1 && spawned == 0;
    ensures \result > 0 ==> *pidfd == handle && \result == spawned && failure == 0;
    ensures failure != 0 ==> \result == -failure;
    ensures released == acquired;
    ensures (failure != 0 || spawned > 0) ==> released == 1;
*/
"""
CUT = r"""    /*@ assert 1 <= n <= 4096 && argv[n] == \null && argv[0] == program; */
    /*@ assert policy == 0 && *pidfd == -1 && argv == owned;
    */
"""
def generate():
    src = CONTROL["SRC"].read_bytes()
    if hashlib.sha256(src).hexdigest() != CONTROL["HASH"]:
        raise SystemExit("Review the spawn proof against the new source")
    raw = src.decode()
    prefix = ARGV["initialized_harness"](ARGV["harness"](raw))
    prefix = prefix[:prefix.index('    return 0;\n}')]
    prefix = prefix.replace('/*@ requires 0 <= supplied_policy;',
                            (HERE / 'contracts.h').read_text() + PRE)
    prefix = prefix.replace('    argv[0] = (char *)data;',
                            '    /*@ ghost acquired = 1; */\n    argv[0] = (char *)data;')
    if prefix.count('ghost acquired = 1;') != 1:
        raise SystemExit('Review the allocation marker')
    start = prefix.index('    ensures *pidfd == -1;')
    prefix = prefix[:start] + POST + prefix[prefix.index('int32_t rt_child_spawn('):]
    end = raw.index('    char *envp[] = { NULL };')
    suffix = raw[end:raw.index('\n}', end) + 2]
    return prefix + CUT + suffix + '\n'

if __name__ == "__main__":
    src = generate()
    if "--emit-only" in sys.argv:
        print(src, end="")
        raise SystemExit
    print("linux.c SHA-256", CONTROL["HASH"], flush=True)
    with tempfile.TemporaryDirectory() as work:
        Path(work, 'spawn.c').write_text(src)
        args = ['frama-c', '-machdep', 'x86_64', '-wp', '-wp-rte',
                '-warn-unsigned-overflow', '-wp-prover', 'qed,cvc4,z3',
                '-wp-split', '-wp-timeout', '12', '-wp-par', '3',
                '-wp-report-json', 'wp.json', 'spawn.c']
        subprocess.run(args, cwd=work, env=dict(os.environ, PWD=work), check=True)
        stats = json.loads(Path(work, 'wp.json').read_text())['wp:global']['wp:main']
        if stats.get('total', 0) <= 0 or stats.get('valid') != stats['total']:
            raise SystemExit("Not all obligations proved")
        print("Verified", stats["valid"], "integrated spawn obligations")
