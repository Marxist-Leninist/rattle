#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Universally check selected final kernel bytes in a restricted x86-64 model."""
import argparse
from dataclasses import dataclass, replace
from hashlib import sha256
import json
from pathlib import Path
import struct
import subprocess

EXPECTED_IMAGE = '81b31b1bec47f214537841200b476efac26a5ccae30c368f195cd44e802d470b'
EXPECTED_BUILD_ID = 'bbbf5ec8b9278983e4ae04e8cdd7f47221aa3ee2'
EXPECTED_MAP = '92678d18599535805b8bec06d64ea4e6b1656d5353c5660a06c51fc32477c010'
EXPECTED_CAPTURE = '3da45f450993757ba113b07c0d927a9cbe4f092cc2f1e83ee470c83a102ca006'
MASK = (1 << 64) - 1
BV = '(_ BitVec 64)'
MEM = '(Array (_ BitVec 64) (_ BitVec 8))'
REGS = ('rax', 'rbx', 'rcx', 'rdx', 'rsi', 'rdi', 'rbp', 'rsp',
        'r8', 'r9', 'r10', 'r11', 'r12', 'r13', 'r14', 'r15')


def bv(value):
    return '#x%016x' % (value & MASK)


def both(*values):
    return '(and ' + ' '.join(values) + ')' if values else 'true'


def either(values):
    return '(or ' + ' '.join(values) + ')' if values else 'false'


def eq(left, right):
    return f'(= {left} {right})'


def add(left, value):
    return f'(bvadd {left} {bv(value)})'


def disjoint(a, a_end, b, b_end):
    return f'(or (bvule {a_end} {b}) (bvule {b_end} {a}))'


def cstring(raw, offset):
    if not 0 <= offset < len(raw):
        raise ValueError('String offset outside table')
    return raw[offset:raw.index(b'\0', offset)].decode('utf-8')


class Elf:
    def __init__(self, path):
        self.raw = Path(path).read_bytes()
        h = struct.unpack_from('<16sHHIQQQIHHHHHH', self.raw)
        if h[0][:7] != b'\x7fELF\x02\x01\x01' or h[2] != 62:
            raise ValueError('Require little-endian ELF64 x86-64')
        if h[11] != 64 or h[12] == 0 or h[13] >= h[12]:
            raise ValueError('Unsupported ELF section table')
        headers = [struct.unpack_from('<IIQQQQIIQQ', self.raw, h[6] + i * h[11])
                   for i in range(h[12])]
        names = self.raw[headers[h[13]][4]:headers[h[13]][4] + headers[h[13]][5]]
        self.sections = []
        for x in headers:
            if x[1] != 8 and x[4] + x[5] > len(self.raw):
                raise ValueError('Section outside ELF')
            self.sections.append(dict(name=cstring(names, x[0]), type=x[1], flags=x[2],
                                      address=x[3], offset=x[4], size=x[5]))
        self.build_ids = []
        for sec in self.sections:
            if sec['type'] != 7:
                continue
            data = self.section(sec['name'])
            p = 0
            while p + 12 <= len(data):
                ns, ds, kind = struct.unpack_from('<III', data, p)
                p += 12
                name = data[p:p + ns].rstrip(b'\0')
                p += (ns + 3) & ~3
                desc = data[p:p + ds]
                p += (ds + 3) & ~3
                if name == b'GNU' and kind == 3:
                    self.build_ids.append(desc.hex())

    def section(self, name):
        choices = [s for s in self.sections if s['name'] == name]
        if len(choices) != 1:
            raise ValueError('Nonunique/missing section ' + name)
        s = choices[0]
        return self.raw[s['offset']:s['offset'] + s['size']]

    def read(self, address, count):
        choices = [s for s in self.sections if s['flags'] & 2 and s['type'] != 8
                   and s['address'] <= address and address + count <= s['address'] + s['size']]
        if len(choices) != 1:
            raise ValueError('Address not uniquely file-backed: ' + hex(address))
        s = choices[0]
        offset = s['offset'] + address - s['address']
        return self.raw[offset:offset + count]


def btf_layout(raw):
    magic, version, flags, hlen, to, tl, so, sl = struct.unpack_from('<HBBIIIII', raw)
    if magic != 0xeb9f or version != 1 or flags != 0 or hlen < 24:
        raise ValueError('Unsupported BTF header')
    if max(hlen + to + tl, hlen + so + sl) > len(raw):
        raise ValueError('BTF sections outside blob')
    strings = raw[hlen + so:hlen + so + sl]
    p, end = hlen + to, hlen + to + tl
    types = {}
    while p < end:
        no, info, value = struct.unpack_from('<III', raw, p)
        p += 12
        kind, count, kflag = (info >> 24) & 31, info & 0xffff, info >> 31
        sizes = {0: 0, 1: 4, 2: 0, 3: 12, 4: 12 * count, 5: 12 * count,
                 6: 8 * count, 7: 0, 8: 0, 9: 0, 10: 0, 11: 0, 12: 0,
                 13: 8 * count, 14: 4, 15: 12 * count, 16: 0, 17: 4,
                 18: 0, 19: 12 * count}
        if kind not in sizes or p + sizes[kind] > end:
            raise ValueError('Unsupported or malformed BTF type')
        t = dict(name=cstring(strings, no), kind=kind, value=value)
        if kind in (4, 5):
            t['members'] = []
            for i in range(count):
                name, typ, off = struct.unpack_from('<III', raw, p + 12 * i)
                t['members'].append(dict(name=cstring(strings, name), type=typ,
                                         bits=off & 0xffffff if kflag else off,
                                         bitfield=off >> 24 if kflag else 0))
        types[len(types) + 1] = t
        p += sizes[kind]
    files = [(i, t) for i, t in types.items() if t['kind'] == 4 and t['name'] == 'file']
    if p != end or len(files) != 1:
        raise ValueError('Nonunique struct file or malformed BTF')
    tid, file = files[0]
    fields = {}
    for name in ('f_op', 'private_data'):
        matches = [m for m in file['members'] if m['name'] == name]
        if len(matches) != 1:
            raise ValueError('Missing/ambiguous struct file member')
        m = matches[0]
        if m['bitfield'] or m['bits'] % 8 or types[m['type']]['kind'] != 2:
            raise ValueError('Require ordinary pointer members')
        offset = m['bits'] // 8
        if offset + 8 > file['value']:
            raise ValueError('Member outside struct file')
        fields[name] = dict(offset=offset, bytes=8, btf_type=m['type'])
    return dict(struct_btf_id=tid, struct_bytes=file['value'], fields=fields,
                btf_type_count=len(types), btf_sha256=sha256(raw).hexdigest())


def symbols(path, raw=None):
    entries = []
    text = raw.decode() if raw is not None else Path(path).read_text()
    for line in text.splitlines():
        address, kind, name = line.split()[:3]
        entries.append((int(address, 16), kind, name))
    result = {}
    for name in ('pidfd_pid', 'pidfd_fops', '__fentry__', '__x86_return_thunk'):
        matches = [x for x in entries if x[2] == name]
        if len(matches) != 1:
            raise ValueError('Missing/ambiguous symbol ' + name)
        address, kind, _ = matches[0]
        result[name] = dict(address=address, type=kind,
                            next_address=min(x[0] for x in entries if x[0] > address))
    return result


class Snapshot:
    """Read only captured file bytes; this checker never opens kernel memory."""
    def __init__(self, receipt_path, original_symbols):
        raw = Path(receipt_path).read_bytes()
        self.receipt = json.loads(raw)
        self.receipt_sha256 = sha256(raw).hexdigest()
        self.inputs = {'snapshot_receipt': (Path(receipt_path), self.receipt_sha256)}
        r = self.receipt
        if (r.get('schema') != 1 or r.get('status') != 'captured'
                or r.get('gnu_build_id') != EXPECTED_BUILD_ID
                or r.get('kernel_release') != '6.8.0-107-generic'
                or r.get('capture_source_sha256') != EXPECTED_CAPTURE):
            raise ValueError('Snapshot provenance does not match the selected kernel')
        self.slide = int(r['relocation_delta'], 16)
        self.symbols = {}
        sizes = {'pidfd_pid': 52, '__fentry__': 15, '__x86_return_thunk': 1}
        for name, original in original_symbols.items():
            address = int(r['symbols'][name], 16)
            if address != (original['address'] + self.slide) & MASK:
                raise ValueError('Inconsistent snapshot symbol relocation')
            self.symbols[name] = dict(original, address=address,
                                     next_address=address + sizes.get(name, 1))
        self.ranges = []
        if len(r['selected_ranges']) != len(sizes):
            raise ValueError('Unexpected snapshot range count')
        seen = set()
        for item in r['selected_ranges']:
            name = item['name']
            if name not in sizes or name in seen or item['size'] != sizes[name]:
                raise ValueError('Unexpected or repeated captured range')
            seen.add(name)
            address = int(item['address'], 16)
            data = (Path(receipt_path).parent / (name + '-running.bin')).read_bytes()
            if (address != self.symbols[name]['address'] or len(data) != sizes[name]
                    or sha256(data).hexdigest() != item['sha256']
                    or data.hex() != item['bytes_hex']):
                raise ValueError('Captured code bytes do not match their receipt')
            self.inputs['snapshot_' + name] = (Path(receipt_path).parent / (name + '-running.bin'), sha256(data).hexdigest())
            self.ranges.append((address, data))
        if seen != set(sizes):
            raise ValueError('Incomplete captured ranges')

    def read(self, address, count):
        choices = [(start, data) for start, data in self.ranges
                   if start <= address and address + count <= start + len(data)]
        if len(choices) != 1:
            raise ValueError('Read outside captured instruction bytes')
        start, data = choices[0]
        return data[address - start:address - start + count]


class View:
    def __init__(self, elf, bounds, patches=None):
        self.elf, self.bounds, self.patches = elf, bounds, patches or {}

    def read(self, address, count):
        raw = self.elf.read(address, count)
        return bytes(self.patches.get(address + i, value) for i, value in enumerate(raw))

    def instruction(self, pc):
        if not any(start <= pc < end for start, end in self.bounds):
            raise ValueError('Control flow outside selected symbols: ' + hex(pc))
        available = min(15, next(end - pc for start, end in self.bounds if start <= pc < end))
        b = self.read(pc, available)
        op, length, args = None, None, ()
        if b[0] in (0xe8, 0xe9):
            length = 5
            target = (pc + length + struct.unpack_from('<i', b, 1)[0]) & MASK
            op, args = ('call' if b[0] == 0xe8 else 'jmp'), (target,)
        elif b[0] in (0x74, 0x75):
            length = 2
            target = (pc + length + struct.unpack_from('<b', b, 1)[0]) & MASK
            op, args = 'jcc', (b[0] == 0x74, target)
        elif b[0] == 0x55:
            op, length, args = 'push', 1, ('rbp',)
        elif b[0] in (0x58, 0x5d):
            op, length, args = 'pop', 1, ('rax' if b[0] == 0x58 else 'rbp',)
        elif b[:3] == b'\x48\xc7\xc0':
            op, length, args = 'mov_imm', 7, ('rax', struct.unpack_from('<i', b, 3)[0])
        elif b[:3] == b'\x48\x89\xe5':
            op, length, args = 'mov_reg', 3, ('rbp', 'rsp')
        elif b[:3] == b'\x48\x81\xbf':
            op, length, args = 'cmp_mem', 11, (struct.unpack_from('<i', b, 3)[0],
                                                 struct.unpack_from('<i', b, 7)[0])
        elif b[:3] == b'\x48\x8b\x87':
            op, length, args = 'mov_mem', 7, ('rax', struct.unpack_from('<i', b, 3)[0])
        elif b[:2] == b'\x31\xff':
            op, length, args = 'xor_edi', 2, ()
        elif b[:5] == b'\x0f\x1f\x44\x00\x00':
            op, length = 'nop', 5  # Multi-byte NOP has no memory operand access.
        elif b[:10] == b'\x66\x2e\x0f\x1f\x84\x00\x00\x00\x00\x00':
            op, length = 'nop', 10
        elif b[0] == 0x90:
            op, length = 'nop', 1
        elif b[0] == 0xc3:
            op, length, args = 'ret', 1, (0,)
        elif b[0] == 0xc2:
            op, length, args = 'ret', 3, (struct.unpack_from('<H', b, 1)[0],)
        else:
            raise ValueError('Unsupported instruction at ' + hex(pc) + ': ' + b.hex())
        if not any(start <= pc and pc + length <= end for start, end in self.bounds):
            raise ValueError('Instruction crosses selected symbol bounds')
        return dict(pc=pc, op=op, size=length, args=args, hex=b[:length].hex())


class Smt:
    def __init__(self):
        self.lines = ['(set-logic QF_AUFBV)', '(set-option :produce-models true)']
        self.count = 0
        for reg in REGS:
            self.lines.append(f'(declare-fun {reg}0 () {BV})')
        self.lines += [f'(declare-fun mem0 () {MEM})', '(declare-fun zf0 () Bool)']

    def define(self, expression, sort=BV):
        self.count += 1
        name = 'v' + str(self.count)
        self.lines.append(f'(define-fun {name} () {sort} {expression})')
        return name

    def load(self, memory, address):
        addr = self.define(address)
        octets = [f'(select {memory} {add(addr, i)})' for i in reversed(range(8))]
        expression = octets[0]
        for octet in octets[1:]:
            expression = f'(concat {expression} {octet})'
        return self.define(expression)

    def store(self, memory, address, value):
        addr = self.define(address)
        for i in range(8):
            octet = f'((_ extract {8 * i + 7} {8 * i}) {value})'
            memory = self.define(f'(store {memory} {add(addr, i)} {octet})', MEM)
        return memory


@dataclass
class State:
    pc: int
    regs: dict
    memory: str = 'mem0'
    zf: str = 'zf0'
    path: tuple = ()
    calls: tuple = ()
    writes: tuple = ()
    steps: int = 0

    def fork(self, **kwargs):
        return replace(self, regs=dict(self.regs), **kwargs)


def execution(elf, sym, layout, patches=None, code=None, slide=0):
    code_names = ('pidfd_pid', '__fentry__', '__x86_return_thunk')
    bounds = [(sym[n]['address'], sym[n]['next_address']) for n in code_names]
    view = View(code or elf, bounds, patches)
    smt = Smt()
    size = layout['struct_bytes']
    stack_start, stack_end = add('rsp0', -8), add('rsp0', 8)
    file_end = add('rdi0', size)
    pre = [f'(bvule rdi0 {bv(MASK - size)})',
           f'(bvuge rsp0 {bv(8)})', f'(bvule rsp0 {bv(MASK - 8)})',
           disjoint('rdi0', file_end, stack_start, stack_end)]
    # Immutability/separation of instruction storage is an explicit precondition.
    for sec in elf.sections:
        if sec['flags'] & 6 == 6:
            a = bv(sec['address'] + slide)
            b = bv(sec['address'] + slide + sec['size'])
            pre += [disjoint('rdi0', file_end, a, b),
                    disjoint(stack_start, stack_end, a, b)]
    fop = smt.load('mem0', add('rdi0', layout['fields']['f_op']['offset']))
    private = smt.load('mem0', add('rdi0', layout['fields']['private_data']['offset']))
    caller_pc = smt.load('mem0', 'rsp0')
    expected = smt.define(f'(ite (= {fop} {bv(sym["pidfd_fops"]["address"])}) '
                          f'{private} {bv(-9)})')
    expected_memory = smt.store('mem0', stack_start, 'rbp0')
    obligations, finals, decoded = [], [], {}

    def require(state, label, proposition):
        obligations.append(dict(label=label, path=both(*state.path), property=proposition))

    def load(state, address, file_read=False):
        allowed = either([
            both(f'(bvuge {address} rdi0)', f'(bvule {address} {add("rdi0", size - 8)})'),
            both(f'(bvuge {address} {stack_start})', f'(bvule {address} rsp0)')])
        require(state, 'read-within-file-or-stack', allowed)
        if file_read:
            # Checked frame simplification: a read of initial memory is valid
            # only if every preceding store interval is disjoint. These are
            # proof obligations at this edge, never additional assumptions.
            require(state, 'file-read-within-file',
                    both(f'(bvuge {address} rdi0)',
                         f'(bvule {address} {add("rdi0", size - 8)})'))
            for written in state.writes:
                require(state, 'file-read-disjoint-from-store',
                        both(f'(bvule {address} {bv(MASK - 8)})',
                             f'(bvule {written} {bv(MASK - 8)})',
                             disjoint(address, add(address, 8), written, add(written, 8))))
            return smt.load('mem0', address)
        return smt.load(state.memory, address)

    def push(state, value):
        address = smt.define(add(state.regs['rsp'], -8))
        require(state, 'write-only-scratch-stack-slot', eq(address, stack_start))
        state.regs['rsp'] = address
        state.memory = smt.store(state.memory, address, value)
        state.writes += (address,)

    todo = [State(sym['pidfd_pid']['address'], {r: r + '0' for r in REGS})]
    while todo:
        state = todo.pop()
        while True:
            state.steps += 1
            if state.steps > 128 or len(finals) + len(todo) > 16:
                raise ValueError('Control-flow exploration bound exceeded')
            ins = view.instruction(state.pc)
            decoded[state.pc] = ins
            op, args = ins['op'], ins['args']
            next_pc = state.pc + ins['size']
            if op == 'call':
                push(state, bv(next_pc))
                state.calls += (next_pc,)
                state.pc = args[0]
                continue
            if op == 'jmp':
                state.pc = args[0]
                continue
            if op == 'jcc':
                condition = state.zf if args[0] else f'(not {state.zf})'
                todo.append(state.fork(pc=next_pc, path=state.path + (f'(not {condition})',)))
                state.path += (condition,)
                state.pc = args[1]
                continue
            if op == 'push':
                push(state, state.regs[args[0]])
            elif op == 'pop':
                value = load(state, state.regs['rsp'])
                state.regs['rsp'] = smt.define(add(state.regs['rsp'], 8))
                state.regs[args[0]] = value
            elif op == 'mov_imm':
                state.regs[args[0]] = bv(args[1])
            elif op == 'mov_reg':
                state.regs[args[0]] = state.regs[args[1]]
            elif op == 'cmp_mem':
                value = load(state, add(state.regs['rdi'], args[0]), file_read=True)
                state.zf = smt.define(eq(value, bv(args[1])), 'Bool')
            elif op == 'mov_mem':
                state.regs[args[0]] = load(state, add(state.regs['rdi'], args[1]), file_read=True)
            elif op == 'xor_edi':
                state.regs['rdi'] = bv(0)  # 32-bit writes zero-extend in x86-64.
                state.zf = 'true'
            elif op == 'ret':
                target = load(state, state.regs['rsp'])
                state.regs['rsp'] = smt.define(add(state.regs['rsp'], 8 + args[0]))
                if state.calls:
                    destination = state.calls[-1]
                    # Check this at the return edge, before any later branch constraints.
                    require(state, 'internal-return-target', eq(target, bv(destination)))
                    state.calls = state.calls[:-1]
                    state.pc = destination
                    continue
                post = [eq(state.regs['rax'], expected), eq(target, caller_pc),
                        eq(state.regs['rsp'], add('rsp0', 8)),
                        eq(state.memory, expected_memory)]
                post += [eq(state.regs[r], r + '0') for r in ('rbx', 'rbp', 'r12', 'r13', 'r14', 'r15')]
                require(state, 'functional-result-and-ABI-frame', both(*post))
                finals.append(dict(path=both(*state.path), postcondition=both(*post),
                                   instruction_steps=state.steps))
                break
            elif op != 'nop':
                raise ValueError('Missing semantics for ' + op)
            state.pc = next_pc
    if len(finals) != 2:
        raise ValueError('Expected both finite conditional paths')
    # One disjunction includes edge obligations before later branches, avoiding
    # assuming that a corrupted internal return follows the intended control flow.
    bad = either([both(x['path'], f'(not {x["property"]})') for x in obligations])
    return dict(smt=smt.lines, precondition=both(*pre), violation=bad,
                finals=finals, obligations=obligations,
                instructions=[decoded[a] for a in sorted(decoded)])


def solver(z3, output, label, ex, condition, expect):
    text = '\n'.join(ex['smt'] + [
        '(assert ' + ex['precondition'] + ')', '(assert ' + condition + ')',
        '(check-sat)'] + (['(get-model)'] if expect == 'sat' else [])) + '\n'
    path = output / (label + '.smt2')
    path.write_text(text)
    run = subprocess.run([str(z3), '-T:30', str(path)], text=True,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=40)
    (output / (label + '.log')).write_text(run.stdout)
    if path.read_text() != text:
        raise ValueError(label + ': solver input file changed during the query')
    lines = run.stdout.splitlines()
    if run.returncode or not lines or lines[0].strip() != expect or '(error ' in run.stdout:
        raise ValueError(label + ': solver did not return ' + expect + '\n' + run.stdout[-2500:])
    return dict(query=label, result=expect, smt_sha256=sha256(text.encode()).hexdigest())


def byte_ranges(instructions):
    addresses = sorted({a for x in instructions for a in range(x['pc'], x['pc'] + x['size'])})
    ranges = []
    for address in addresses:
        if ranges and address == ranges[-1]['end_exclusive']:
            ranges[-1]['end_exclusive'] += 1
            ranges[-1]['bytes'] += 1
        else:
            ranges.append(dict(start=address, end_exclusive=address + 1, bytes=1))
    return ranges


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--image', type=Path, required=True)
    ap.add_argument('--system-map', type=Path, required=True)
    ap.add_argument('--z3', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--snapshot', type=Path, help='check a matching captured runtime-code receipt')
    a = ap.parse_args()
    before = {
        'checker': (Path(__file__).resolve(), sha256(Path(__file__).read_bytes()).hexdigest()),
        'solver': (a.z3.resolve(), sha256(a.z3.read_bytes()).hexdigest()),
    }
    a.output.mkdir(parents=True, exist_ok=True)
    if (a.output / 'summary.json').exists():
        raise SystemExit('Use a fresh output directory; completed evidence already exists')
    elf = Elf(a.image)
    digest = sha256(elf.raw).hexdigest()
    if digest != EXPECTED_IMAGE or elf.build_ids != [EXPECTED_BUILD_ID]:
        raise SystemExit('Review required: image hash/build ID differs from selected Ubuntu image')
    map_bytes = a.system_map.read_bytes()
    map_digest = sha256(map_bytes).hexdigest()
    if map_digest != EXPECTED_MAP:
        raise SystemExit('Review required: symbol-map digest differs from the selected kernel map')
    before.update(image=(a.image.resolve(), digest),
                  system_map=(a.system_map.resolve(), map_digest))
    sym = symbols(a.system_map, map_bytes)
    layout = btf_layout(elf.section('.BTF'))
    snapshot = Snapshot(a.snapshot, sym) if a.snapshot else None
    if snapshot:
        sym = snapshot.symbols
        before.update(snapshot.inputs)
    slide = snapshot.slide if snapshot else 0
    code = snapshot or elf
    nominal = execution(elf, sym, layout, code=code, slide=slide)
    results = [solver(a.z3, a.output, 'nominal-universal', nominal,
                      nominal['violation'], 'unsat')]
    for i, path in enumerate(nominal['finals']):
        results.append(solver(a.z3, a.output, 'path-' + str(i), nominal, path['path'], 'sat'))
    ins = nominal['instructions']
    one = lambda op: next(x for x in ins if x['op'] == op)
    branch, error, compare, value = (one(op) for op in ('jcc', 'mov_imm', 'cmp_mem', 'mov_mem'))
    pops = [x for x in ins if x['op'] == 'pop']
    return_site = one('ret')['pc']
    mutations = [
        ('inverted-type-test', branch['pc'], b'\x75'),
        ('wrong-error-pointer', error['pc'] + 3, struct.pack('<i', -8)),
        ('wrong-fops-address', compare['pc'] + 7, struct.pack('<i', compare['args'][1] + 1)),
        ('wrong-fops-field', compare['pc'] + 3, struct.pack('<i', compare['args'][0] + 8)),
        ('wrong-private-field', value['pc'] + 3, struct.pack('<i', value['args'][1] - 8)),
        ('corrupt-frame-restore', pops[-1]['pc'], b'\x58'),
        ('return-stack-change', return_site, b'\xc2'),
    ]
    controls = []
    for name, address, replacement in mutations:
        patch = {address + i: byte for i, byte in enumerate(replacement)}
        changed = execution(elf, sym, layout, patch, code=code, slide=slide)
        result = solver(a.z3, a.output, 'fault-' + name, changed, changed['violation'], 'sat')
        result.update(name=name, address=hex(address),
                      original=code.read(address, len(replacement)).hex(),
                      replacement=replacement.hex())
        controls.append(result)
        print('PASS: counterexample for', name)
    # Fail closed if an instruction cannot be decoded; never skip unknown bytes.
    try:
        execution(elf, sym, layout, {sym['pidfd_pid']['address']: 0x0f,
                                   sym['pidfd_pid']['address'] + 1: 0x0b}, code=code, slide=slide)
    except ValueError as error:
        if 'Unsupported instruction' not in str(error):
            raise
        fail_closed = str(error)
    else:
        raise ValueError('Unknown-instruction negative control was accepted')
    ranges = byte_ranges(ins)
    executable = [s for s in elf.sections if s['flags'] & 6 == 6]
    bindings = {}
    for name, (path, expected_digest) in before.items():
        final_digest = sha256(path.read_bytes()).hexdigest()
        if final_digest != expected_digest:
            raise ValueError('Input changed during validation: ' + name)
        bindings[name] = dict(path=str(path), before_sha256=expected_digest,
                              after_sha256=final_digest, unchanged=True)
    report = dict(
        status='proved_under_stated_model', complete=True, input_bindings=bindings,
        mode='captured-runtime-snapshot' if snapshot else 'on-disk-image',
        snapshot_receipt=str(a.snapshot) if snapshot else None,
        snapshot_receipt_sha256=snapshot.receipt_sha256 if snapshot else None,
        snapshot_capture=snapshot.receipt if snapshot else None,
        image=str(a.image), image_sha256=digest, build_id=elf.build_ids[0],
        system_map=str(a.system_map), system_map_sha256=map_digest,
        checker_sha256=before['checker'][1], solver_sha256=before['solver'][1],
        solver_version=subprocess.check_output([str(a.z3), '-version'], text=True).strip(),
        btf=layout, symbols={n: {k: hex(v) if k.endswith('address') else v for k, v in x.items()}
                            for n, x in sym.items()},
        queries=results, semantic_negative_controls=controls,
        unknown_instruction_rejected=fail_closed, finite_paths=len(nominal['finals']),
        proof_obligations=len(nominal['obligations']),
        decoded_instructions=[{**x, 'pc': hex(x['pc'])} for x in ins],
        covered_ranges=[{**x, 'start': hex(x['start']), 'end_exclusive': hex(x['end_exclusive'])}
                        for x in ranges],
        covered_instruction_bytes=sum(x['bytes'] for x in ranges),
        allocated_executable_bytes=sum(s['size'] for s in executable),
        text_bytes=next(s['size'] for s in executable if s['name'] == '.text'),
        contract='For all states satisfying valid separated file/stack and immutable code '
                 'conditions in the restricted sequential x86-64 model: return private_data '
                 'iff f_op equals the mapped pidfd_fops address, otherwise ERR_PTR(-EBADF); '
                 'restore callee-saved registers and return stack; only scratch stack is written.',
        boundary=('Captured runtime instruction snapshot, without proof of continuous runtime '
                  'stability. ' if snapshot else
                  'On-disk instructions, including actual on-disk fentry and return thunk; '
                  'not runtime-patched code. ') +
                 'The ISA model/decoder/solver, scheduler, concurrency, interrupts, '
                 'signal delivery and full kernel remain outside this proof.')
    (a.output / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
    (a.output / 'obligations.json').write_text(json.dumps(nominal['obligations'], indent=2) + '\n')
    print('UNSAT: universal postcondition and memory/control-flow obligations')
    print('SAT:', len(nominal['finals']), 'reachable finite paths')
    print('COVERED:', report['covered_instruction_bytes'], 'unique instruction bytes;', report['mode'])
    print('EVIDENCE:', a.output)


if __name__ == '__main__':
    main()
