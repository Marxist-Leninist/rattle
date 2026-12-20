#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Require six solver counterexamples and one decoder rejection on in-memory edits."""
from pathlib import Path
import sys

sys.dont_write_bytecode = True
from helpers import Helpers, Image, PREFIX, require, solve


def changed(image, op, before, after):
    _, body, offset = image.function(PREFIX+op)
    old, new = bytes.fromhex(before), bytes.fromhex(after)
    require(len(old) == len(new) and body.count(old) == 1, "review mutation for "+op)
    return Image(image.raw[:offset]+body.replace(old, new)+image.raw[offset+len(body):])


def main():
    require(len(sys.argv) == 2, "usage: helpers_negative.py EXECUTABLE")
    image = Image(Path(sys.argv[1]).read_bytes())
    for op, before, after in [
        ("observation_gate", "b802000000", "b801000000"),
        ("take_fd", "48c7c0ffffffff", "48c7c0feffffff"),
        ("lose_ownership", "b801000000", "b800000000"),
        ("spawn_errno", "4881f801f0ffff", "4881f800f0ffff"),
        ("stop_errno", "4881f8ff0f0000", "4881f8fe0f0000"),
        ("decode_wait", "4881f840010000", "4881f841010000"),
    ]:
        mutant = changed(image, op, before, after)
        require(not solve(Helpers(mutant, op).query()), "undetected mutation for "+op)
        print("Counterexample for mutated", op)
    mutant = changed(image, "spawn_errno", "486bc0ff", "90909090")
    try:
        Helpers(mutant, "spawn_errno").query()
    except ValueError as exc:
        require(str(exc).startswith("unsupported spawn_errno+"), "unexpected error")
        print("Rejected unsupported instruction")
    else:
        raise ValueError("unsupported instruction went undetected")


if __name__ == "__main__":
    main()
