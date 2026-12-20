# SPDX-License-Identifier: Apache-2.0
"""Read the particular ELF64 PIE format emitted by the Linux hosted linker."""
from struct import unpack_from, iter_unpack


def require(condition, why):
    if not condition:
        raise ValueError(why)


def name_at(data, offset):
    require(0 <= offset < len(data), "invalid name")
    return data[offset:data.index(0, offset)].decode("utf-8")


class Image:
    def __init__(self, image):
        self.raw = image
        ident, kind, arch, _, _, ph, sh, _, _, pw, pn, sw, sn, names = unpack_from(
            "<16sHHIQQQIHHHHHH", image)
        require(ident[:7] == b"\x7fELF\x02\x01\x01" and kind == 3 and arch == 62,
                "expected little-endian x86-64 PIE")
        require(pw == 56 and sw == 64 and 0 < names < sn, "unsupported ELF tables")
        programs = [unpack_from("<II6Q", image, ph + pw*i) for i in range(pn)]
        self.loads = [p for p in programs if p[0] == 1]
        self.sections = [unpack_from("<II4QII2Q", image, sh + sw*i) for i in range(sn)]
        strs = self.data(names)
        self.names = [name_at(strs, s[0]) for s in self.sections]
        self.symbols = {}
        for i, s in enumerate(self.sections):
            if s[1] != 2:  # SHT_SYMTAB
                continue
            table = self.data(s[6])
            for n, info, _, idx, addr, size in iter_unpack("<IBBHQQ", self.data(i)):
                if not (info & 15 == 2 and 0 < idx < sn):
                    continue
                key = (self.names[idx], name_at(table, n))
                self.symbols.setdefault(key, []).append((addr, size))

        self.relocations = {}
        for i, s in enumerate(self.sections):
            if s[1] == 4 and s[2] & 2:  # allocated SHT_RELA
                for off, info, addend in iter_unpack("<QQq", self.data(i)):
                    require(off not in self.relocations, "conflicting relocations")
                    self.relocations[off] = (info, addend)
        require(".rela.dyn" in self.names and ".relr.dyn" not in self.names,
                "expected explicit dynamic relocations")

    def data(self, i):
        s = self.sections[i]
        require(s[4] + s[5] <= len(self.raw), "truncated section")
        return self.raw[s[4]:s[4]+s[5]]

    def code(self, section, addr, size):
        require(self.names.count(section) == 1, "missing or duplicate section "+section)
        s = self.sections[self.names.index(section)]
        require(0 < size and s[3] <= addr and addr+size <= s[3]+s[5], "code outside section")
        require(s[2] & 7 == 6, "code must be allocated, executable and read-only")
        off = s[4] + addr - s[3]
        segments = [p for p in self.loads if p[3] <= addr and addr+size <= p[3]+p[5]]
        require(len(segments) == 1 and segments[0][1] == 5 and
                segments[0][2]+addr-segments[0][3] == off, "unexpected executable mapping")
        require(not any(addr-7 <= r < addr+size for r in self.relocations), "dynamic text fixup")
        require(off+size <= len(self.raw), "truncated code")
        return self.raw[off:off+size], off

    def function(self, name, section=".rattle.text"):
        hits = self.symbols.get((section, name), [])
        require(len(hits) == 1, "expected one function "+section+" "+name)
        addr, size = hits[0]
        raw, offset = self.code(section, addr, size)
        return addr, raw, offset

    def resolve(self, name):
        # The emitted veneer computes the address of an indirect jump using
        # RIP-relative LEA, MOV r10d, SUB, MOV eax,8, JMP r11. Only scratch
        # registers change. The common PIE load bias cancels in both jumps.
        addr, code, _ = self.function(name)
        require(len(code) == 24 and code[:3] == bytes.fromhex("4c8d1d") and
                code[7:9] == bytes.fromhex("41ba") and
                code[13:] == bytes.fromhex("4d2bdab80800000041ffe3"),
                "unsupported import veneer")
        dest = addr + 7 + unpack_from("<i", code, 3)[0] - unpack_from("<I", code, 9)[0]
        prefix = b"\xf4" + name.encode("ascii") + b"\0"
        stub, _ = self.code(".rattle.imports", dest-len(prefix), len(prefix)+6)
        require(stub[:-4] == prefix+b"\xff\x25", "wrong import record")
        slot = dest + 6 + unpack_from("<i", stub, len(stub)-4)[0]
        target, _, _ = self.function(name, ".text")
        require(slot % 8 == 0 and any(p[3] <= slot and slot+8 <= p[3]+p[6] and
                                      p[1] == 6 for p in self.loads), "invalid import slot")
        require(self.relocations.get(slot) == (8, target), "wrong C relocation")
        return addr, slot, target
