#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check every emitter byte against the baseline data and export the row-dot cubin."""
import ctypes as C
import hashlib
import json
from pathlib import Path
import sys

EXPECTED = "00017864dc3a4ac835c247207d31d3ec68a074a0223bfaf455b601d5b2f22cb9"


def checked_emit(fn, *args):
    frame = (C.c_uint8 * (2984 + 128))()
    C.memset(frame, 0xA5, len(frame))
    size = fn(*args, C.byref(frame, 64))
    if size != 2984 or bytes(frame[:64] + frame[-64:]) != b"\xA5" * 128:
        raise RuntimeError("Wrong output size or damaged emitter canary")
    return bytes(frame[64:-64])


def main(directory):
    root = Path(directory).resolve()
    library = C.CDLL(str(root / "rowdot.so"))
    baseline = json.loads((root / "baseline.json").read_text())["modes"]
    emit_old = library.rattle_emit_sm75_cubin_v3
    emit_old.argtypes, emit_old.restype = [C.c_uint64, C.c_void_p], C.c_uint64
    emit_new = library.rattle_emit_sm75_rowdot
    emit_new.argtypes, emit_new.restype = [C.c_void_p], C.c_uint64
    original = [checked_emit(emit_old, i) for i in range(13)]
    for mode, blob in enumerate(original):
        if hashlib.sha256(blob).hexdigest() != baseline[str(mode)]["sha256"]:
            raise RuntimeError(f"Changed legacy mode {mode}")
    untouched = (C.c_uint8 * 2984)()
    for invalid in (13, 14, 2**64 - 1):
        if emit_old(invalid, untouched) != 0 or any(untouched):
            raise RuntimeError("Legacy mode range changed")
    rowdot = checked_emit(emit_new)
    reference = bytearray(original[12])
    # IMAD.WIDE at slot 12 selects R8 in place of R0 for the second operand.
    position = 1664 + 12 * 16 + 3
    flips = {position: 8}
    for index, mask in flips.items():
        reference[index] ^= mask
    if rowdot != reference or hashlib.sha256(rowdot).hexdigest() != EXPECTED:
        raise RuntimeError("Unexpected encoding outside the pinned register index bit")
    (root / "rowdot.cubin").write_bytes(rowdot)
    result = dict(cubin_sha256=EXPECTED, cubin_bytes=len(rowdot), legacy_modes_unchanged=13,
                  old_invalid_modes_rejected=3, emission_guard_bytes_checked=14*128,
                  mode12_byte_xor=flips)
    (root / "emit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main(sys.argv[1])
