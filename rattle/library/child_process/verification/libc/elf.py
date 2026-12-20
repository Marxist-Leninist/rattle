# SPDX-License-Identifier: Apache-2.0
"""Rejecting ELF64 metadata reader for the pinned libc/monitor proof inputs.

This parser and the ABI interpretation remain trusted. Loader tables are read
through PT_DYNAMIC and PT_LOAD, not inferred from section names alone.
"""
from struct import unpack_from, iter_unpack


def require(condition, message):
    if not condition:
        raise ValueError(message)


class ELF:
    def __init__(self, raw):
        self.raw = raw
        require(len(raw) >= 64, 'Truncated ELF header')
        h = unpack_from('<16sHHIQQQIHHHHHH', raw)
        ident, kind, arch, version, _, phoff, shoff, _, ehsize, phsize, phnum, shsize, shnum, names = h
        require(ident[:7] == b'\x7fELF\x02\x01\x01' and kind == 3 and arch == 62 and version == 1,
                'Expected ELF64 little-endian x86-64 ET_DYN')
        require(ehsize == 64 and phsize == 56 and shsize == 64 and 0 < names < shnum,
                'Unsupported ELF table layout')
        require(phoff + phsize*phnum <= len(raw) and shoff + shsize*shnum <= len(raw),
                'Truncated ELF tables')
        self.programs = [unpack_from('<II6Q', raw, phoff + phsize*i) for i in range(phnum)]
        self.loads = [p for p in self.programs if p[0] == 1]
        for p in self.loads:
            require(p[5] <= p[6] and p[2] + p[5] <= len(raw), 'Malformed load segment')
        self.sections = [unpack_from('<II4QII2Q', raw, shoff + shsize*i) for i in range(shnum)]
        strings = self.section_data(names)
        self.section_names = [self.string(strings, s[0]) for s in self.sections]
        dynamics = [p for p in self.programs if p[0] == 2]
        require(len(dynamics) == 1, 'Expected one PT_DYNAMIC')
        dynamic = dynamics[0]
        require(dynamic[5] % 16 == 0 and self.file_offset(dynamic[3], dynamic[5]) == dynamic[2],
                'Unmapped PT_DYNAMIC')
        self.dynamic = {}
        terminated = False
        for tag, value in iter_unpack('<qQ', raw[dynamic[2]:dynamic[2]+dynamic[5]]):
            if tag == 0:
                terminated = True
                break
            self.dynamic.setdefault(tag, []).append(value)
        require(terminated and 22 not in self.dynamic, 'Missing dynamic terminator or text relocations')
        symtabs = [(i, s) for i, s in enumerate(self.sections) if s[1] == 11]
        require(len(symtabs) == 1, 'Expected one dynamic symbol table')
        i, symbols = symtabs[0]
        require(symbols[9] == 24 and symbols[5] % 24 == 0 and 0 <= symbols[6] < shnum,
                'Malformed dynamic symbol table')
        strs = self.sections[symbols[6]]
        require(strs[1] == 3 and symbols[3] == self.tag(6) and self.tag(11) == 24,
                'Dynamic symbol metadata differs from loader tags')
        require(strs[3] == self.tag(5) and strs[5] == self.tag(10),
                'Dynamic string metadata differs from loader tags')
        require(self.file_offset(symbols[3], symbols[5]) == symbols[4] and
                self.file_offset(strs[3], strs[5]) == strs[4], 'Unmapped symbol metadata')
        self.dynstr = self.section_data(symbols[6])
        self.symbols = []
        for index, (name, info, other, shndx, value, size) in enumerate(iter_unpack('<IBBHQQ', self.section_data(i))):
            self.symbols.append({'index': index, 'name': self.string(self.dynstr, name),
                                 'type': info & 15, 'binding': info >> 4, 'visibility': other & 3,
                                 'section': shndx, 'value': value, 'size': size})
        versym = self.tag(0x6ffffff0, optional=True)
        self.versions = [0]*len(self.symbols) if versym is None else list(unpack_from(
            '<' + 'H'*len(self.symbols), self.at(versym, 2*len(self.symbols))))
        self.version_defs = self._version_defs()
        self.version_needs = self._version_needs()
        self.relocations = {}
        self._rela(7, 8, 9)
        if self.tag(23, optional=True) is not None:
            require(self.tag(20) == 7, 'Expected RELA PLT relocations')
            self._rela(23, 2, None)
        self.relr_addresses = set()
        address = self.tag(36, optional=True)
        if address is not None:
            size = self.tag(35)
            require(self.tag(37) == 8 and size % 8 == 0, 'Malformed RELR table')
            cursor = None
            for (entry,) in iter_unpack('<Q', self.at(address, size)):
                if entry & 1 == 0:
                    require(entry % 8 == 0, 'Unaligned RELR base')
                    self.relr_addresses.add(entry)
                    cursor = entry + 8
                else:
                    require(cursor is not None, 'RELR bitmap without a base')
                    for bit in range(1, 64):
                        if entry & (1 << bit):
                            self.relr_addresses.add(cursor + (bit-1)*8)
                    cursor += 63*8
        require(not (set(self.relocations) & self.relr_addresses), 'Conflicting RELA and RELR targets')

    @staticmethod
    def string(table, offset):
        require(0 <= offset < len(table), 'Invalid string offset')
        end = table.find(b'\0', offset)
        require(end >= offset, 'Unterminated string')
        return table[offset:end].decode('ascii')

    def tag(self, number, optional=False):
        values = self.dynamic.get(number, [])
        if optional and not values:
            return None
        require(len(values) == 1, 'Missing or duplicate dynamic tag ' + str(number))
        return values[0]

    def file_offset(self, address, size):
        require(size > 0, 'Empty mapped range')
        hits = [p for p in self.loads if p[3] <= address and address+size <= p[3]+p[5]]
        require(len(hits) == 1 and hits[0][1] & 4, 'Range lacks one readable file mapping')
        return hits[0][2] + address - hits[0][3]

    def at(self, address, size):
        offset = self.file_offset(address, size)
        return self.raw[offset:offset+size]

    def section_data(self, index):
        require(0 <= index < len(self.sections), 'Invalid section index')
        section = self.sections[index]
        require(section[1] != 8 and section[4]+section[5] <= len(self.raw), 'Unbacked or truncated section')
        return self.raw[section[4]:section[4]+section[5]]

    def _version_defs(self):
        address = self.tag(0x6ffffffc, optional=True)
        if address is None:
            return {}
        count = self.tag(0x6ffffffd)
        result = {}
        for index in range(count):
            version, _, number, aux_count, _, aux, following = unpack_from('<HHHHIII', self.at(address, 20))
            require(version == 1 and aux_count > 0 and number not in result, 'Malformed version definition')
            name, _ = unpack_from('<II', self.at(address+aux, 8))
            result[number] = self.string(self.dynstr, name)
            require(bool(following) == (index+1 < count), 'Bad version-definition chain')
            address += following
        return result

    def _version_needs(self):
        address = self.tag(0x6ffffffe, optional=True)
        if address is None:
            return {}
        count = self.tag(0x6fffffff)
        result = {}
        for index in range(count):
            version, aux_count, file, aux, following = unpack_from('<HHIII', self.at(address, 16))
            require(version == 1 and aux_count > 0, 'Malformed version requirement')
            cursor = address + aux
            for j in range(aux_count):
                _, _, other, name, next_aux = unpack_from('<IHHII', self.at(cursor, 16))
                number = other & 0x7fff
                require(number not in result, 'Duplicate version requirement')
                result[number] = {'file': self.string(self.dynstr, file), 'name': self.string(self.dynstr, name)}
                require(bool(next_aux) == (j+1 < aux_count), 'Bad version-requirement chain')
                cursor += next_aux
            require(bool(following) == (index+1 < count), 'Bad version-requirement chain')
            address += following
        return result

    def _rela(self, address_tag, size_tag, entry_tag):
        address = self.tag(address_tag, optional=True)
        if address is None:
            return
        size = self.tag(size_tag)
        if entry_tag is not None:
            require(self.tag(entry_tag) == 24, 'Unsupported RELA record size')
        require(size % 24 == 0, 'Malformed RELA table')
        if size == 0:
            return
        for offset, info, addend in iter_unpack('<QQq', self.at(address, size)):
            require(offset not in self.relocations, 'Duplicate RELA target')
            require(info >> 32 < len(self.symbols), 'Invalid relocation symbol')
            self.relocations[offset] = {'type': info & 0xffffffff, 'symbol': info >> 32,
                                        'addend': addend, 'table_tag': address_tag}

    def symbol(self, name, defined=True):
        matches = [s for s in self.symbols if s['name'] == name and bool(s['section']) == defined]
        require(len(matches) == 1, 'Missing or ambiguous symbol ' + name)
        result = dict(matches[0])
        version = self.versions[result['index']]
        result['version_hidden'] = bool(version & 0x8000)
        result['version_index'] = version & 0x7fff
        result['version'] = self.version_defs.get(result['version_index']) if defined else self.version_needs.get(result['version_index'])
        return result

    def function(self, name):
        symbol = self.symbol(name)
        require(symbol['type'] == 2 and symbol['visibility'] == 0 and 0 < symbol['section'] < len(self.sections),
                'Expected a defined default-visibility function (not IFUNC)')
        address, size = symbol['value'], symbol['size']
        require(size > 0, 'Empty function')
        section = self.sections[symbol['section']]
        require(section[2] & 7 == 6 and section[3] <= address and address+size <= section[3]+section[5],
                'Function is not in an allocated read-only executable section')
        segments = [p for p in self.loads if p[3] <= address and address+size <= p[3]+p[5]]
        require(len(segments) == 1 and segments[0][1] == 5, 'Function lacks one read-only executable mapping')
        require(not any(address-7 <= r < address+size for r in set(self.relocations) | self.relr_addresses),
                'Dynamic relocation overlaps selected instructions')
        data = self.at(address, size)
        return symbol, data

    def needed(self):
        return [self.string(self.dynstr, offset) for offset in self.dynamic.get(1, [])]

    def imported_function(self, name):
        symbol = self.symbol(name, defined=False)
        require(symbol['type'] == 2 and symbol['visibility'] == 0, 'Unexpected imported function kind')
        slots = [(offset, rel) for offset, rel in self.relocations.items()
                 if rel['symbol'] == symbol['index'] and rel['type'] == 7 and rel['table_tag'] == 23]
        require(len(slots) == 1 and slots[0][1]['addend'] == 0, 'Missing unique loader JUMP_SLOT import')
        offset = slots[0][0]
        require(any(p[1] == 6 and p[3] <= offset and offset+8 <= p[3]+p[6] for p in self.loads),
                'Imported function slot is not mapped writable data')
        return symbol, offset

    def tls_reference(self, address, name='errno'):
        symbol = self.symbol(name)
        require(symbol['type'] == 6 and symbol['size'] == 4, 'Expected four-byte STT_TLS errno')
        tls = [p for p in self.programs if p[0] == 7]
        require(len(tls) == 1 and symbol['value'] + symbol['size'] <= tls[0][6],
                'TLS symbol exceeds PT_TLS allocation')
        require(address in self.relocations, 'TLS offset read lacks a dynamic relocation')
        rel = self.relocations[address]
        require(rel['type'] == 18, 'Expected R_X86_64_TPOFF64')
        if rel['symbol'] == 0:
            offset = rel['addend']
        else:
            require(rel['symbol'] == symbol['index'], 'TLS relocation names another symbol')
            offset = symbol['value'] + rel['addend']
        require(offset == symbol['value'], 'TLS relocation does not identify errno within its module')
        require(self.file_offset(address, 8) >= 0, 'TLS slot lacks a file mapping')
        require(any(p[0] == 0x6474e552 and p[3] <= address and address+8 <= p[3]+p[6]
                    for p in self.programs), 'TLS relocation slot is outside GNU_RELRO')
        return {'symbol': symbol, 'relocation': rel, 'tls_symbol_offset': offset,
                'slot_elf_vaddr': address, 'tls_mem_size': tls[0][6], 'tls_alignment': tls[0][7]}
