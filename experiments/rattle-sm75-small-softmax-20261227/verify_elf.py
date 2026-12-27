#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Replay the two-image ELF checks. Requires Python 3.8+ and z3-solver."""
import argparse
import json
from pathlib import Path
import struct

import z3

from softmax_elf import (InvalidImage, PROFILES, assemble, checked_image,
                         digest, inspect_layout, reconstruct, require)


def proof(condition, expected):
    solver = z3.SolverFor("QF_BV")
    solver.set(timeout=10000)
    solver.add(condition)
    result = solver.check()
    require(result == expected, f"unexpected solver result {result}, wanted {expected}")
    if result == z3.sat:
        return {"result": "sat", "witness": {str(k): solver.model()[k].as_long()
                                             for k in solver.model().decls()}}
    return {"result": "unsat"}


def obligations(p, occupied, size):
    """Quantifier-free counterexample search over 64-bit byte indices."""
    slot, lane, byte = z3.BitVecs("slot lane byte", 64)
    start, end = p.offset, p.offset+p.length
    count = p.length//16
    require(count*16 == p.length and 0 < start < end < size < 2**64, "proof bounds")

    def write_violation(stride=16, extra=0, bias=0):
        addr = start + bias + stride*slot + lane
        relative = addr-start
        bad = [z3.ULT(addr, start), z3.UGE(addr, end), z3.UGE(addr, size),
               z3.LShR(relative, 4) != slot, (relative & 15) != lane]
        bad += [z3.And(z3.UGE(addr, a), z3.ULT(addr, b)) for a, b in occupied]
        return z3.And(z3.ULT(slot, count+extra), z3.ULT(lane, 16), z3.Or(*bad))

    relative = byte-start
    idx, shift = z3.LShR(relative, 4), relative & 15
    hole = z3.And(z3.UGE(byte, start), z3.ULT(byte, end),
                  z3.Or(z3.UGE(idx, count), z3.UGE(shift, 16), start+idx*16+shift != byte))
    return {
        "slot_byte_range_disjoint_and_inverse": proof(write_violation(), z3.unsat),
        "every_text_byte_covered": proof(hole, z3.unsat),
        "mutant_stride_15": proof(write_violation(stride=15), z3.sat),
        "mutant_extra_slot": proof(write_violation(extra=1), z3.sat),
        "mutant_shift_one_byte": proof(write_violation(bias=1), z3.sat),
    }


def rejected(call, *args):
    try:
        call(*args)
    except InvalidImage as exc:
        return str(exc)
    raise RuntimeError(f"unexpected acceptance by {call.__name__}")


def negatives(k, p, buf, sweep):
    a, b = p.offset, p.offset+p.length

    def section(i):
        return b + 64*i

    def pos(i):
        return struct.unpack_from("<Q", buf, section(i)+24)[0]

    sym = pos(3) + 24*struct.unpack_from("<I", buf, section(3)+44)[0]
    info = pos(8)
    probes = {
        "machine": 18, "target": 49, "program_table": 32, "section_table": 40,
        "string_table_size": section(1)+32, "text_offset": section(13)+24,
        "text_size": section(13)+32, "text_flags": section(13)+8,
        "second_executable_section": (section(4)+8, 4), "register_info": section(13)+47,
        "shared_size": section(14)+32, "function_size": sym+16,
        "function_symbol": sym, "function_section": sym+6,
        "constant_bank": pos(12), "register_record": pos(7)+8,
        "argument_size": info+34, "parameter_offset": info+50, "parameter_width": info+54,
        "attribute_overrun": (info+3, 128), "relocation_symbol": pos(11)+12,
        "relocation_target": section(11)+44, "load_extent": b+15*64+56+32,
        "load_permissions": b+15*64+56+4,
    }
    results = {}
    for name, item in probes.items():
        index, mask = item if isinstance(item, tuple) else (item, 1)
        mutant = buf[:index] + bytes([buf[index] ^ mask]) + buf[index+1:]
        results[name] = rejected(inspect_layout, k, mutant)
    results["truncated"] = rejected(inspect_layout, k, buf[:-1])
    results["appended"] = rejected(inspect_layout, k, buf+b"\0")
    results["other_kernel"] = rejected(checked_image, "bwd" if k == "fwd" else "fwd", buf)
    scaffold = buf[:a]+bytes(p.length)+buf[b:]
    results["nonzero_placeholder"] = rejected(assemble, k, buf, buf[a:b])
    results["short_code"] = rejected(assemble, k, scaffold, buf[a:b-1])
    results["long_code"] = rejected(assemble, k, scaffold, buf[a:b]+b"\0")
    for name, index in [("unparsed_note", pos(5)+24), ("first_slot", a), ("last_slot", b-1)]:
        mutant = buf[:index] + bytes([buf[index] ^ 1]) + buf[index+1:]
        results[name] = rejected(checked_image, k, mutant)
    if sweep:
        for index in range(len(buf)):
            mutant = buf[:index] + bytes([buf[index] ^ 1]) + buf[index+1:]
            rejected(checked_image, k, mutant)
    return {"targeted_rejections": results, "single_low_bit_flips_rejected": len(buf) if sweep else 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="6c3f76cd rattle_gpu_fp32_softmax.rt")
    parser.add_argument("--emitted-dir", type=Path, help="also compare original Rattle output files")
    parser.add_argument("--sweep", action="store_true", help="flip bit 0 at every byte position")
    opts = parser.parse_args()
    source = opts.source.read_bytes()
    report = {"upstream": "6c3f76cd", "source_sha256": digest(source),
              "z3": z3.get_version_string(), "logic": "QF_BV", "kernels": {}}
    for k, p in PROFILES.items():
        buf = reconstruct(k, source)
        if opts.emitted_dir:
            file = opts.emitted_dir / (p.entry.replace("rattle_", "rattle_emitted_")+".cubin")
            emitted = checked_image(k, file.read_bytes())
            require(emitted == buf, "reconstruction differs from emitted image")
        report["kernels"][k] = {
            "entry": p.entry, "sha256": digest(buf), "bytes": len(buf),
            "original_emitted_bytes_compared": bool(opts.emitted_dir),
            "text_bytes": p.length, "offset": p.offset, "regs": p.regs,
            "shared_bytes": p.shared, "parameter_widths": p.arg_sizes,
            "proofs": obligations(p, inspect_layout(k, buf), len(buf)),
            "mutations": negatives(k, p, buf, opts.sweep),
        }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
