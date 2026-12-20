#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Change one ABI property at a time in memory. No mutated ELF is executed."""
from pathlib import Path
import sys

sys.dont_write_bytecode = True
from check import Trace, solve
from image import Image, require


def mutate(image, name, before, after, last=False):
    before, after = bytes.fromhex(before), bytes.fromhex(after)
    _, code, offset = image.function(name)
    require(len(before) == len(after) and before in code, "mutation site missing")
    if not last:
        require(code.count(before) == 1, "ambiguous mutation")
    pos = offset + code.rindex(before)
    return Image(image.raw[:pos] + after + image.raw[pos+len(before):])


def main(path):
    image = Image(Path(path).read_bytes())
    spawn = "child_process::rt_child_spawn::adapter"
    wait = "child_process::rt_child_wait"
    stop = "child_process::rt_child_stop::adapter"
    # Each semantic fault must have a satisfying counterexample. A parser
    # failure, timeout or inconsistent input assumptions fail this test.
    bad = mutate(image, wait, "4863c0", "488bc0", last=True)
    bad = mutate(bad, wait+"::adapter", "4863c0", "488bc0")
    for case, op, mutant in [
        ("slice length replaced by pointer", "spawn",
         mutate(image, spawn, "498b72d8", "498b72e0")),
        ("wrong output address", "stop", mutate(image, stop, "498b72d8", "498b72d0")),
        ("missing signed result conversion", "wait", bad),
        ("insufficient stack alignment", "spawn", mutate(image, spawn, "4883e0f0", "4883e0f8")),
        ("incorrect frame restoration", "stop", mutate(image, stop, "488b6d00", "488b6df0")),
    ]:
        require(not solve(Trace(mutant, op).query()), "missed fault: "+case)
        print("COUNTEREXAMPLE", case)

    # The relocation check operates before symbolic execution. Redirecting
    # the imported function must therefore fail at the link check itself.
    from struct import pack
    _, slot, address = image.resolve("rt_child_wait")
    _, _, other = image.resolve("rt_child_stop")
    old, new = pack("<QQq", slot, 8, address), pack("<QQq", slot, 8, other)
    require(image.raw.count(old) == 1, "ambiguous relocation")
    try:
        Image(image.raw.replace(old, new)).resolve("rt_child_wait")
    except ValueError as exc:
        if str(exc) != "wrong C relocation":
            raise
        print("REJECTED wrong C relocation")
    else:
        raise ValueError("missed redirected C function")


if __name__ == "__main__":
    main(sys.argv[1])
