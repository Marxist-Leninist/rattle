# SPDX-License-Identifier: Apache-2.0
"""Offline verifier for two specific Turing softmax ELF images at 6c3f76cd.

No assembler, CUDA, FFI or external dependencies needed. Never load an image
from a second file read. Pass the returned immutable bytes to the driver.
"""
import hashlib
import json
import re
import struct
from pathlib import Path
from typing import NamedTuple


class InvalidImage(ValueError):
    pass


def require(cond, why):
    if not cond:
        raise InvalidImage(why)


class Profile(NamedTuple):
    entry: str
    offset: int
    length: int
    regs: int
    shared: int
    arg_sizes: tuple
    text_sha: str
    zero_sha: str
    cubin_sha: str


# Hashes from receipts/rattle_emitted_meta.json, checked against the upstream
# SHA256SUMS.txt. These values never come from the image or the current build.
PROFILES = {
    "fwd": Profile("rattle_online_softmax_fwd", 2688, 6400, 20, 64, (8, 8, 4, 4, 4),
                   "e3b27d3b7c363ef3b90f71fbfcc0f494b5b3a2ac6435f0d716d452becfc8bfae",
                   "054bf75f3452159e9470dc6971124468f084a36a3ea9adec1260d8eea06a25d5",
                   "df1053634ff21d640f7f296ba5841d4eb0d8639de54cd9972acf524d2f65be19"),
    "bwd": Profile("rattle_softmax_bwd_vjp", 2304, 3200, 27, 32, (8, 8, 8, 4, 4),
                   "698077e052e93f3e5bdc9629fdfe87c09ba7b510798daa33924a2aa3fa39be8f",
                   "53a9edcdf9905fe33112ea74c9151213a64dc9dc4a80124154ff189ee5777a65",
                   "46a1ff11f901c65635991306d33c8e93ff53b06b09e8832fa0247602a16923c8"),
}
SOURCE_SHA = "ffdb6892d7f4c7cbf69499278f09fa0aec6e14fd5410cc516243f376370112f8"


def digest(buf):
    return hashlib.sha256(buf).hexdigest()


def span(buf, start, size):
    require(0 <= start <= len(buf) and 0 <= size <= len(buf) - start, "bounds")
    return buf[start:start+size]


def cstr(table, start):
    stop = table.find(b"\0", start)
    require(0 <= start <= stop, "string bounds")
    return table[start:stop]


class Section(NamedTuple):
    name: int
    kind: int
    flags: int
    va: int
    offset: int
    size: int
    link: int
    info: int
    align: int
    entsize: int

    def contents(self, buf):
        require(self.kind != 8, "NOBITS is not file data")
        return span(buf, self.offset, self.size)


def attributes(buf):
    """Read CUDA EIFMT_BVAL/HVAL/SVAL records in these two images."""
    out = {}
    pos = 0
    while pos < len(buf):
        fmt, tag, val = struct.unpack("<BBH", span(buf, pos, 4))
        pos += 4
        if fmt == 4:
            require(val % 4 == 0, "nv.info payload alignment")
            value = span(buf, pos, val)
            pos += val
        else:
            require(fmt == 3 or (fmt == 2 and val <= 255), "nv.info record")
            value = val
        out.setdefault((fmt, tag), []).append(value)
    return out


def check_abi(p, sections, symbols, buf, entry_ndx, *, constant=12, global_info=7):
    total = sum(p.arg_sizes)
    const = sections[constant]
    require(const.size == 0x160 + total and not any(const.contents(buf)), "constant bank")
    sym = [i for i, s in enumerate(symbols) if s[1:] == (3, 0, constant, 0, 0)]
    require(len(sym) == 1, "constant symbol")
    meta = attributes(sections[global_info].contents(buf))
    require(meta.get((4, 0x2f)) == [struct.pack("<II", entry_ndx, p.regs)], "register count")
    for tag in (0x11, 0x12):
        for pair in meta.get((4, tag), []):
            require(len(pair) == 8, "stack record")
            idx, size = struct.unpack("<II", pair)
            require(0 < idx < len(symbols) and symbols[idx][1] & 15 == 2 and size == 0,
                    "stack reference")
    info = attributes(sections[global_info+1].contents(buf))
    require(info.get((4, 0x0a)) == [struct.pack("<IHH", sym[0], 0x160, total)]
            and info.get((3, 0x19)) == [total], "argument bank")
    expected = []
    offset = 0
    for ordinal, size in enumerate(p.arg_sizes):
        # ptxas KPARAM_INFO records carry the length in bits 18..31.
        require(offset % size == 0, "argument alignment")
        expected.append(struct.pack("<IHHI", 0, ordinal, offset, 0x1f000 | size << 18))
        offset += size
    require(info.get((4, 0x17)) == expected[::-1], "argument layout")
    for tag in (0x1c, 0x28):
        values = info.get((4, tag), [])
        require(len(values) == 1 and values[0], "instruction offset table")
        offsets = [x for x, in struct.iter_unpack("<I", values[0])]
        require(offsets == sorted(set(offsets)) and
                all(x % 16 == 0 and x < p.length for x in offsets), "instruction offsets")
    return info


def inspect_layout(kind, buf):
    """Check the specific ELF profile independently of the image digests."""
    p = PROFILES[kind]
    require(type(buf) is bytes, "immutable bytes required")
    end = p.offset + p.length
    require(len(buf) == end + 15*64 + 4*56, "image size")
    header = struct.unpack_from("<16sHHIQQQIHHHHHH", buf)
    ph = end + 15*64
    ident = bytes.fromhex("7f454c46020101410800000000000000")
    require(header == (ident, 2, 190, 1, 0, ph, end, 0x06004b04, 64, 56, 4, 64, 15, 1),
            "ELF header")
    sec = [Section(*struct.unpack_from("<IIQQQQIIQQ", buf, end + 64*i)) for i in range(15)]
    require(not any(sec[0]), "null section")
    e = p.entry
    names = ["", ".shstrtab", ".strtab", ".symtab", ".debug_frame", ".note.nv.tkinfo",
             ".note.nv.cuinfo", ".nv.info", ".nv.info."+e, ".nv.callgraph", ".nv.rel.action",
             ".rel.debug_frame", ".nv.constant0."+e, ".text."+e, ".nv.shared."+e]
    kinds = [0, 3, 3, 2, 1, 7, 7, 0x70000000, 0x70000000, 0x70000001, 0x7000000b, 9, 1, 1, 8]
    flags = [0, 0, 0, 0, 0, 0x2000000, 0x1000000, 0, 0x40, 0, 0, 0x40, 0x42, 6, 0x43]
    links = [0, 0, 0, 2, 0, 0, 5, 3, 3, 3, 0, 3, 0, 3, 0]
    aligns = [0, 1, 1, 8, 1, 4, 4, 4, 4, 4, 8, 8, 4, 128, 4]
    units = [0, 0, 0, 24, 0, 0, 0, 0, 0, 8, 8, 16, 0, 0, 0]
    shstr = sec[1].contents(buf)
    entry_ndx = sec[3].info
    infos = [0, 0, 0, entry_ndx, 0, 0, 0, 0, 13, 0, 0, 4, 13, p.regs << 24 | entry_ndx, 13]
    cursor = 64
    occupied = [(0, cursor), (end, ph), (ph, len(buf))]
    for i, s in enumerate(sec[1:], 1):
        require(cstr(shstr, s.name) == names[i].encode(), "section name")
        require((s.kind, s.flags, s.va, s.link, s.info, s.align, s.entsize) ==
                (kinds[i], flags[i], 0, links[i], infos[i], aligns[i], units[i]), "section metadata")
        require(s.size > 0 and s.size % (s.entsize or 1) == 0, "section length")
        require(s.offset == (cursor+s.align-1)//s.align*s.align, "section order/alignment")
        require(not any(span(buf, cursor, s.offset-cursor)), "nonzero padding")
        if i == 14:
            require(s.offset == end and s.size == p.shared, "shared memory")
            continue
        require(s.size <= end-s.offset, "section range")
        cursor = s.offset+s.size
        if i != 13:
            occupied.append((s.offset, cursor))
    require((sec[13].offset, sec[13].size) == (p.offset, p.length), "text range")
    # PHDR and the final PT_LOAD deliberately cover the same program table.
    # The RW shared-memory segment has zero file bytes.
    c0 = sec[12].offset
    expected = [(6, 5, ph, 0, 0, 224, 224, 8), (1, 5, c0, 0, 0, end-c0, end-c0, 8),
                (1, 6, end, 0, 0, 0, p.shared, 8), (1, 5, ph, 0, 0, 224, 224, 8)]
    require(list(struct.iter_unpack("<IIQQQQQQ", buf[ph:])) == expected, "program headers")
    names = sec[2].contents(buf)
    syms = list(struct.iter_unpack("<IBBHQQ", sec[3].contents(buf)))
    require(not any(syms[0]) and 1 <= entry_ndx == len(syms)-1, "symbol count")
    for i, (name, info, other, sh, value, size) in enumerate(syms[1:], 1):
        tag = cstr(names, name)
        require(0 < sh < len(sec), "symbol section")
        if i == entry_ndx:
            require(tag == p.entry.encode() and (info, other, sh, value, size) ==
                    (0x12, 0x10, 13, 0, p.length), "entry symbol")
        elif info == 3:
            require(not (other or value or size) and tag == cstr(shstr, sec[sh].name), "section symbol")
        else:
            require(info == 2 and not other and sh == 13 and tag.startswith(b"$__internal_") and
                    value % 16 == size % 16 == 0 and 0 < size <= p.length-value, "device symbol")
    seen = set()
    for off, ref in struct.iter_unpack("<QQ", sec[11].contents(buf)):
        require(ref == entry_ndx << 32 | 2 and off % 4 == 0 and off+8 <= sec[4].size and
                not seen.intersection(range(off, off+8)), "debug relocation")
        seen.update(range(off, off+8))
    check_abi(p, sec, syms, buf, entry_ndx)
    return occupied


def checked_image(kind, buf):
    """Validate the actual bytes, including opaque metadata and padding."""
    p = PROFILES[kind]
    inspect_layout(kind, buf)
    a, b = p.offset, p.offset+p.length
    require(digest(buf[a:b]) == p.text_sha, "text digest")
    require(digest(buf[:a]+bytes(p.length)+buf[b:]) == p.zero_sha, "envelope digest")
    require(digest(buf) == p.cubin_sha, "image digest")
    return buf


def assemble(kind, scaffold, code):
    p = PROFILES[kind]
    inspect_layout(kind, scaffold)
    a, b = p.offset, p.offset+p.length
    require(not any(scaffold[a:b]), "nonzero placeholder")
    require(digest(scaffold) == p.zero_sha, "envelope digest")
    require(type(code) is bytes and len(code) == p.length, "code size")
    return checked_image(kind, scaffold[:a]+code+scaffold[b:])


def reconstruct(kind, source):
    """Derive SASS independently from the pinned Rattle table literals."""
    p = PROFILES[kind]
    require(digest(source) == SOURCE_SHA, "Rattle source digest")
    arrays = []
    for name, width in (("LO", 64), ("HI_BODY", 41), ("CTRL24", 23)):
        pattern = r"const " + kind.upper() + "_" + name + r": \[u\d+; \d+\] = \[(.*?)\];"
        match = re.findall(pattern, source.decode(), flags=re.S)
        require(len(match) == 1, "Rattle table")
        items = [int(x.strip(), 16) for x in match[0].split(",") if x.strip()]
        require(len(items)*16 == p.length and all(0 <= x < 1 << width for x in items), "slot fields")
        arrays.append(items)
    code = b"".join(struct.pack("<QQ", lo, hi | ctrl << 41) for lo, hi, ctrl in zip(*arrays))
    envelope = json.loads(Path(__file__).with_name("elf_envelopes.json").read_text())[kind]
    prefix, suffix = (bytes.fromhex("".join(envelope[key])) for key in ("before_text", "after_text"))
    require(len(prefix) == p.offset, "envelope boundary")
    return assemble(kind, prefix+bytes(p.length)+suffix, code)
