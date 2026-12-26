#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Offline consistency check for the shipped receipts, independent of the compiler."""
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE / "results" / (name + ".json")).read_text())


def check():
    build, emit, cpu, gpu, corpus = map(read, ("build", "emit", "layout", "live", "corpus"))
    valid = (
        sha256((HERE / "rowdot.patch").read_bytes()).hexdigest() == build["patch_sha256"]
        and build["broadcast_index_rejected"] and not build["standalone_axioms_file"]
        and build["shared_axioms_file"] and emit["mode12_byte_xor"] == {"1859": 8}
        and emit["legacy_modes_unchanged"] == 13 and emit["old_invalid_modes_rejected"] == 3
        and emit["cubin_sha256"] == cpu["cubin_sha256"] == gpu["cubin_sha256"]
        and cpu["oracle"] == gpu["oracle"] and cpu["bounds"] == gpu["bounds"]
        and cpu["gpu"] is None and gpu["sm"] == 75 and gpu["driver"] == "libcuda"
        and gpu["damaged_canaries"] == gpu["fallback_rows"] == 0
        and gpu["checked_canary_words"] == 2686 and gpu["negative_checks"] == 13
        and gpu["oracle"]["pairs"] == corpus["identical_pairs"] == 17828
        and gpu["bounds"]["peak_raw_integer"] == 2**24
    )
    for group, count in [("oracle", 17828), ("bounds", 7)]:
        r = gpu[group]
        valid &= (r["pairs"] == r["psd_checks"] == count and r["raw_moments"] == count*6
                  and r["centred_checks"] == count*3 and r["mismatches"] == 0)
    if not valid:
        raise ValueError("Inconsistent receipts")
    print("PASS: patch and receipts consistent, no hardware rerun")


if __name__ == "__main__":
    check()
