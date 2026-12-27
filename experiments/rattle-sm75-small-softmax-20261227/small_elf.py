# SPDX-License-Identifier: Apache-2.0
"""Independent CUDA ELF/ABI validation for six warp-packed softmax images."""
import json
from functools import lru_cache
from pathlib import Path
import re
import struct

from softmax_elf import Profile, Section, check_abi, cstr, digest, require, span

PROFILE_SHA = "53c9d503b4f925473e4898ac0040fbd3c81718728d07164fc0e9b2da01a2c403"
# Ordinal, register count and launch widths, checked independently of input ELF.
ABI = {
    "rattle_forward_32":     (0, 14, (8, 8, 4)),
    "rattle_backward_32":    (1, 16, (8, 8, 8, 4)),
    "rattle_joint_32":       (2, 15, (8, 8, 8, 8, 4)),
    "rattle_forward_small":  (3, 18, (8, 8, 4, 4, 4)),
    "rattle_backward_small": (4, 18, (8, 8, 8, 4, 4)),
    "rattle_joint_small":    (5, 20, (8, 8, 8, 8, 4, 4, 4)),
}


@lru_cache(maxsize=6)
def profile(name):
    require(name in ABI, "unknown kernel")
    raw = Path(__file__).with_name("small_profiles.json").read_bytes()
    require(digest(raw) == PROFILE_SHA, "small profile digest")
    manifest = json.loads(raw)
    require(set(manifest) == set(ABI), "kernel set")
    item = manifest[name]
    i, regs, sizes = ABI[name]
    require((item["kind"], item["registers"], tuple(item["arg_sizes"])) == (i, regs, sizes),
            "profile ABI")
    p = Profile(name, item["offset"], item["length"], regs, 0, sizes, item["text_sha"],
                item["zero_sha"], item["cubin_sha"])
    prefix, suffix = bytes.fromhex(item["prefix"]), bytes.fromhex(item["suffix"])
    require(len(prefix) == p.offset and 0 < p.length <= 6400 and p.length % 16 == 0,
            "profile dimensions")
    require(digest(prefix+bytes(p.length)+suffix) == p.zero_sha, "profile envelope")
    return p, prefix, suffix


def inspect_small_layout(name, buf):
    p, _, _ = profile(name)
    end = p.offset + p.length
    ph = end + 12*64
    require(type(buf) is bytes and len(buf) == ph+3*56, "immutable image size")
    ident = bytes.fromhex("7f454c46020101330700000000000000")
    require(struct.unpack_from("<16sHHIQQQIHHHHHH", buf) ==
            (ident, 2, 190, 0x81, 0, ph, end, 0x004b054b, 64, 56, 3, 64, 12, 1), "ELF header")
    sec = [Section(*struct.unpack_from("<IIQQQQIIQQ", buf, end + 64*i)) for i in range(12)]
    require(not any(sec[0]), "null section")
    names = ["", ".shstrtab", ".strtab", ".symtab", ".debug_frame", ".nv.info",
             ".nv.info."+name, ".nv.callgraph", ".nv.rel.action", ".rel.debug_frame",
             ".nv.constant0."+name, ".text."+name]
    kinds = [0, 3, 3, 2, 1, 0x70000000, 0x70000000, 0x70000001, 0x7000000b, 9, 1, 1]
    flags = [0, 0, 0, 0, 0, 0, 0x40, 0, 0, 0x40, 0x42, 6]
    links = [0, 0, 0, 2, 0, 3, 3, 3, 0, 3, 0, 3]
    infos = [0, 0, 0, 6, 0, 0, 11, 0, 0, 4, 11, p.regs << 24 | 6]
    aligns = [0, 1, 1, 8, 1, 4, 4, 4, 8, 8, 4, 128]
    units = [0, 0, 0, 24, 0, 0, 0, 8, 8, 16, 0, 0]
    shstr = sec[1].contents(buf)
    cursor = 64
    occupied = [(0, cursor), (end, ph), (ph, len(buf))]
    for i, s in enumerate(sec[1:], 1):
        require(cstr(shstr, s.name) == names[i].encode(), "section name")
        require((s.kind, s.flags, s.va, s.link, s.info, s.align, s.entsize) ==
                (kinds[i], flags[i], 0, links[i], infos[i], aligns[i], units[i]), "section metadata")
        require(0 < s.size <= end-s.offset and s.size % (s.entsize or 1) == 0, "section length")
        require(s.offset == (cursor+s.align-1)//s.align*s.align, "section order/alignment")
        require(not any(span(buf, cursor, s.offset-cursor)), "nonzero padding")
        cursor = s.offset+s.size
        if i != 11:
            occupied.append((s.offset, cursor))
    require((sec[11].offset, sec[11].size) == (p.offset, p.length), "text range")
    c0 = sec[10].offset
    expected = [(6, 5, ph, 0, 0, 168, 168, 8), (1, 5, c0, 0, 0, end-c0, end-c0, 8),
                (1, 5, ph, 0, 0, 168, 168, 8)]
    require(list(struct.iter_unpack("<IIQQQQQQ", buf[ph:])) == expected, "program headers")
    table = sec[2].contents(buf)
    syms = list(struct.iter_unpack("<IBBHQQ", sec[3].contents(buf)))
    require(len(syms) == 7 and not any(syms[0]), "symbol count")
    for i, target in enumerate((11, 10, 4, 7, 8), 1):
        require(syms[i][1:] == (3, 0, target, 0, 0) and
                cstr(table, syms[i][0]) == names[target].encode(), "section symbol")
    require(cstr(table, syms[6][0]) == name.encode() and
            syms[6][1:] == (0x12, 0x10, 11, 0, p.length), "entry symbol")
    require(sec[9].contents(buf) == struct.pack("<QQ", 68, 6 << 32 | 2)
            and sec[4].size >= 76, "debug relocation")
    info = check_abi(p, sec, syms, buf, 6, constant=10, global_info=5)
    require(info.get((4, 0x10)) == [struct.pack("<III", 256, 1, 1)], "required block size")
    # Bind advertised EXIT and SHFL offsets to the low opcode bits in these schedules.
    # This checks agreement between metadata and bytes, not hardware execution.
    text = sec[11].contents(buf)
    for tag, opcode in ((0x1c, 0x94d), (0x28, 0xf89)):
        expected = [x for x in range(0, p.length, 16)
                    if struct.unpack_from("<H", text, x)[0] & 0xfff == opcode]
        actual = [x for x, in struct.iter_unpack("<I", info[4, tag][0])]
        require(actual == expected, "instruction table")
    return occupied


def checked_small_image(name, buf):
    """Return the verified bytes for a specific entry, or raise InvalidImage."""
    p, prefix, suffix = profile(name)
    inspect_small_layout(name, buf)
    a, b = p.offset, p.offset+p.length
    require(buf[:a] == prefix and buf[b:] == suffix, "envelope bytes")
    require(digest(buf[a:b]) == p.text_sha and digest(buf) == p.cubin_sha, "image digest")
    return buf


def reconstruct_small(name, source_bytes):
    """Recreate each image from the literal arrays in small.rt without CUDA."""
    p, prefix, suffix = profile(name)
    arrays = []
    for field, width in (("L", 64), ("H", 41), ("C", 23)):
        pattern = "const K" + str(ABI[name][0]) + field + r": \[u\d+; \d+\] = \[(.*?)\];"
        match = re.findall(pattern, source_bytes.decode(), flags=re.S)
        require(len(match) == 1, "Rattle table")
        items = [int(x.strip(), 16) for x in match[0].split(",") if x.strip()]
        require(len(items)*16 == p.length and all(0 <= x < 1 << width for x in items), "slot fields")
        arrays.append(items)
    code = b"".join(struct.pack("<QQ", lo, hi | ctrl << 41) for lo, hi, ctrl in zip(*arrays))
    return checked_small_image(name, prefix+code+suffix)
