#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Replay the six small-row ELF checks and symbolic byte address obligations."""
import argparse
import json
from pathlib import Path
import struct
import z3

from small_elf import ABI, PROFILE_SHA, checked_small_image, inspect_small_layout, profile, reconstruct_small
from softmax_elf import digest, require
from verify_elf import obligations, rejected


def negatives(name, p, buf, sweep):
    a, b = p.offset, p.offset+p.length

    def section(i):
        return b + 64*i

    def pos(i):
        return struct.unpack_from("<Q", buf, section(i)+24)[0]

    def xor(index, mask=1):
        return buf[:index] + bytes([buf[index] ^ mask]) + buf[index+1:]

    sym = pos(3)+24*6
    info = pos(6)
    req = info + struct.unpack_from("<Q", buf, section(6)+32)[0]-12
    shfl = next(i for i in range(a, b, 16) if struct.unpack_from("<H", buf, i)[0] & 0xfff == 0xf89)
    probes = {
        "machine": 18, "target": 48, "program_table": 32, "section_table": 40,
        "string_table_size": section(1)+32, "text_offset": section(11)+24,
        "text_size": section(11)+32, "text_flags": section(11)+8,
        "register_info": section(11)+47, "function_size": sym+16,
        "function_symbol": sym, "function_section": sym+6,
        "constant_bank": pos(10), "register_record": pos(5)+8,
        "argument_size": info+26, "parameter_offset": info+42, "parameter_width": info+46,
        "relocation_symbol": pos(9)+12, "relocation_target": section(9)+44,
        "load_extent": b+12*64+56+32, "load_permissions": b+12*64+56+4,
        "block_x": req, "block_y": req+4, "block_z": req+8, "shuffle_opcode": shfl,
    }
    results = {k: rejected(inspect_small_layout, name, xor(idx)) for k, idx in probes.items()}
    results["attribute_overrun"] = rejected(inspect_small_layout, name, xor(info+3, 128))
    results["second_executable_section"] = rejected(inspect_small_layout, name, xor(section(4)+8, 4))
    results["truncated"] = rejected(inspect_small_layout, name, buf[:-1])
    results["appended"] = rejected(inspect_small_layout, name, buf+b"\0")
    results["opaque_data"] = rejected(checked_small_image, name, xor(pos(4)+24))
    results["text"] = rejected(checked_small_image, name, xor(a))
    for other in ABI:
        if other != name:
            results["wrong_entry_"+other] = rejected(checked_small_image, other, buf)
    if sweep:
        for index in range(len(buf)):
            rejected(checked_small_image, name, xor(index))
    return {"targeted_rejections": results, "single_low_bit_flips_rejected": len(buf) if sweep else 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path(__file__).with_name("small.rt"))
    parser.add_argument("--reference-dir", type=Path, help="compare ptxas reference cubins")
    parser.add_argument("--sweep", action="store_true", help="flip bit 0 at every byte position")
    opts = parser.parse_args()
    source = opts.source.read_bytes()
    report = {"profile_sha256": PROFILE_SHA, "source_sha256": digest(source),
              "z3": z3.get_version_string(), "logic": "QF_BV", "kernels": {}}
    for name in ABI:
        p, _, _ = profile(name)
        buf = reconstruct_small(name, source)
        if opts.reference_dir:
            reference = checked_small_image(name, (opts.reference_dir/(name+".cubin")).read_bytes())
            require(reference == buf, "reference bytes differ")
        report["kernels"][name] = {
            "sha256": digest(buf), "bytes": len(buf), "text_bytes": p.length, "offset": p.offset,
            "reference_bytes_compared": bool(opts.reference_dir), "block": [256, 1, 1],
            "regs": p.regs, "shared_bytes": p.shared, "parameter_widths": p.arg_sizes,
            "proofs": obligations(p, inspect_small_layout(name, buf), len(buf)),
            "mutations": negatives(name, p, buf, opts.sweep),
        }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
