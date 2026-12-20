# SPDX-License-Identifier: Apache-2.0
"""Small rejecting x86-64 byte interpreter and SMT emitter.

This validator is trusted Python, not a formally proved general ISA model.
Only normally completing instruction steps are represented; the README states
the mapping, TLS, syscall, concurrency, and CET premises explicitly.
"""
from dataclasses import dataclass, field
from struct import unpack_from

REGS = ('rax', 'rcx', 'rdx', 'rbx', 'rsp', 'rbp', 'rsi', 'rdi',
        'r8', 'r9', 'r10', 'r11', 'r12', 'r13', 'r14', 'r15')
B64 = '(_ BitVec 64)'
MEM = '(Array (_ BitVec 64) (_ BitVec 8))'


def bv(value, width=64):
    return '(_ bv%d %d)' % (value % (1 << width), width)


def app(op, *args):
    return '(' + op + ' ' + ' '.join(args) + ')'


def both(*args):
    return 'true' if not args else args[0] if len(args) == 1 else app('and', *args)


def either(*args):
    return 'false' if not args else args[0] if len(args) == 1 else app('or', *args)


def same(a, b):
    return app('=', a, b)


def plus(a, b):
    return app('bvadd', a, b)


def read(mem, address, bits=64):
    words = [app('select', mem, plus(address, bv(i))) for i in reversed(range(bits//8))]
    result = words[0]
    for word in words[1:]:
        result = app('concat', result, word)
    return result


def write(mem, address, value, bits=32):
    for i in range(bits//8):
        byte = '((_ extract %d %d) %s)' % (i*8+7, i*8, value)
        mem = app('store', mem, plus(address, bv(i)), byte)
    return mem


def low32(value):
    return '((_ extract 31 0) %s)' % value


def zext32(value):
    return '((_ zero_extend 32) %s)' % value


def disjoint(a, an, b, bn):
    return either(app('bvule', plus(a, bv(an)), b), app('bvule', plus(b, bv(bn)), a))


class Formula:
    def __init__(self):
        self.lines = ['(set-logic QF_AUFBV)', '(set-option :produce-models true)']
        self.counter = 0
        self.assumptions = []

    def declare(self, name, sort):
        self.lines.append('(declare-fun %s () %s)' % (name, sort))
        return name

    def define(self, value, sort=B64):
        name = 'step_%d' % self.counter
        self.counter += 1
        self.lines.append('(define-fun %s () %s %s)' % (name, sort, value))
        return name

    def assume(self, value):
        self.assumptions.append(value)

    def query(self, additional='true', model=False):
        return '\n'.join(self.lines + ['(assert %s)' % x for x in self.assumptions] +
                         ['(assert %s)' % additional, '(check-sat)'] +
                         (['(get-model)'] if model else []) + [''])


def decode(code, offset):
    """Decode supported encodings from bytes; reject every other encoding."""
    b = code[offset:]
    if b.startswith(bytes.fromhex('f30f1efa')):
        return ('endbr64', 4)
    if len(b) >= 7 and b[:2] in (b'\x48\x8b', b'\x48\x8d') and b[2] & 0xc7 == 5:
        return ('load_rip' if b[1] == 0x8b else 'lea_rip', 7,
                REGS[(b[2] >> 3) & 7], unpack_from('<i', b, 3)[0])
    if len(b) >= 9 and b[0:2] == b'\x64\x48' and b[3:5] == b'\x04\x25':
        op = {0x03: 'add_fs_abs', 0x2b: 'sub_fs_abs', 0x89: 'store_fs_abs'}.get(b[2])
        if op is not None:
            return (op, 9, unpack_from('<i', b, 5)[0])
    if b.startswith(b'\xc3'):
        return ('ret', 1, 0)
    if len(b) >= 3 and b[0] == 0xc2:
        return ('ret', 3, unpack_from('<H', b, 1)[0])
    if len(b) >= 2 and b[0] == 0x31 and b[1] & 0xc0 == 0xc0:
        return ('xor32', 2, REGS[b[1] & 7], REGS[(b[1] >> 3) & 7])
    if len(b) >= 5 and b[0] == 0xe9:
        return ('jmp', 5, unpack_from('<i', b, 1)[0])
    if len(b) >= 3 and 0x48 <= b[0] <= 0x4f and b[1] == 0x89 and b[2] & 0xc0 == 0xc0:
        src = ((b[2] >> 3) & 7) + (8 if b[0] & 4 else 0)
        dest = (b[2] & 7) + (8 if b[0] & 1 else 0)
        return ('mov64', 3, REGS[dest], REGS[src])
    if len(b) >= 7 and b[:2] == b'\x80\x3d':
        return ('cmp8_rip', 7, unpack_from('<i', b, 2)[0], b[6])
    if len(b) >= 2 and b[0] in (0x74, 0x75, 0x77, 0x73):
        return ({0x74: 'je', 0x75: 'jne', 0x77: 'ja', 0x73: 'jae'}[b[0]],
                2, unpack_from('<b', b, 1)[0])
    if len(b) >= 5 and 0xb8 <= b[0] <= 0xbf:
        return ('imm32', 5, REGS[b[0]-0xb8], unpack_from('<I', b, 1)[0])
    if b.startswith(b'\x0f\x05'):
        return ('syscall', 2)
    if len(b) >= 6 and b[:2] == b'\x48\x3d':
        return ('cmp_rax_imm', 6, unpack_from('<i', b, 2)[0])
    if len(b) >= 2 and b[0] == 0xf7 and b[1] & 0xf8 in (0xd8, 0xd0):
        return ('neg32' if b[1] & 0xf8 == 0xd8 else 'not32', 2, REGS[b[1] & 7])
    if len(b) >= 3 and b[:2] == b'\x64\x89' and b[2] & 0xc0 == 0 and b[2] & 7 not in (4, 5):
        return ('store32_fs_reg', 3, REGS[b[2] & 7], REGS[(b[2] >> 3) & 7])
    raise ValueError('Unsupported instruction bytes at function offset %d: %s' % (offset, b[:15].hex()))


@dataclass
class State:
    regs: dict
    memory: str = 'memory_before'
    path: tuple = ()
    pc: int = 0
    zf: str = 'zf_before'
    cf: str = 'cf_before'
    trace: tuple = ()
    syscalls: tuple = ()
    result: dict = field(default_factory=dict)

    def copy(self):
        return State(dict(self.regs), self.memory, tuple(self.path), self.pc,
                     self.zf, self.cf, tuple(self.trace), tuple(self.syscalls), dict(self.result))


class Execution:
    def __init__(self, functions, entry, follow, formula):
        self.functions = functions
        self.entry = entry
        self.follow = set(follow)
        self.f = formula
        self.ends = []
        self.initial = {r: formula.declare('before_'+r, B64) for r in REGS}
        for name in ('load_bias', 'fs_base', 'module_tls_offset', 'return_pc',
                     'kernel_rax', 'kernel_rcx', 'kernel_r11'):
            formula.declare(name, B64)
        for name in ('memory_before', 'memory_after_syscall'):
            formula.declare(name, MEM)
        for name in ('zf_before', 'cf_before', 'zf_after_syscall', 'cf_after_syscall'):
            formula.declare(name, 'Bool')
        start = State(dict(self.initial), pc=functions[entry]['address'])
        self.walk(start)

    def locate(self, pc):
        hits = [(name, f, pc-f['address']) for name, f in self.functions.items()
                if f['address'] <= pc < f['address']+len(f['code'])]
        if len(hits) != 1:
            raise ValueError('Instruction pointer lacks exactly one captured function')
        return hits[0]

    def finish(self, state, kind, **kwargs):
        state.result = {'kind': kind, **kwargs}
        self.ends.append(state)

    def walk(self, s):
        while True:
            if len(s.trace) >= 64:
                self.finish(s, 'rejected', reason='Instruction budget exceeded')
                return
            try:
                name, function, offset = self.locate(s.pc)
                ins = decode(function['code'], offset)
            except ValueError as exc:
                self.finish(s, 'rejected', reason=str(exc))
                return
            op, size, *args = ins
            current, following = s.pc, s.pc+size
            s.trace += ({'function': name, 'offset': offset, 'bytes': function['code'][offset:offset+size].hex(),
                         'operation': op, 'operands': args},)
            s.pc = following
            if op == 'endbr64':
                pass
            elif op in ('load_rip', 'lea_rip'):
                reg, disp = args
                address = plus('load_bias', bv(following+disp))
                s.regs[reg] = self.f.define(read(s.memory, address) if op == 'load_rip' else address)
            elif op in ('add_fs_abs', 'sub_fs_abs', 'store_fs_abs'):
                address = plus('fs_base', bv(args[0]))
                if op == 'store_fs_abs':
                    s.memory = self.f.define(write(s.memory, address, s.regs['rax'], 64), MEM)
                else:
                    old = s.regs['rax']
                    operand = read(s.memory, address)
                    result = app('bvadd' if op == 'add_fs_abs' else 'bvsub', old, operand)
                    s.regs['rax'] = self.f.define(result)
                    s.zf = self.f.define(same(s.regs['rax'], bv(0)), 'Bool')
                    s.cf = self.f.define(app('bvult', s.regs['rax'], old) if op == 'add_fs_abs'
                                            else app('bvult', old, operand), 'Bool')
            elif op == 'ret':
                target = self.f.define(read(s.memory, s.regs['rsp']))
                s.regs['rsp'] = self.f.define(plus(s.regs['rsp'], bv(8+args[0])))
                self.finish(s, 'return', pc=target)
                return
            elif op == 'xor32':
                dest, src = args
                value = app('bvxor', low32(s.regs[dest]), low32(s.regs[src]))
                s.regs[dest] = self.f.define(zext32(value))
                s.zf, s.cf = same(s.regs[dest], bv(0)), 'false'
            elif op == 'jmp':
                target = following+args[0]
                followed = any(self.functions[n]['address'] == target for n in self.follow)
                inside = function['address'] <= target < function['address']+len(function['code'])
                if followed or inside:
                    s.pc = target
                else:
                    self.finish(s, 'tail', pc=plus('load_bias', bv(target)))
                    return
            elif op == 'mov64':
                s.regs[args[0]] = s.regs[args[1]]
            elif op == 'cmp8_rip':
                value = read(s.memory, plus('load_bias', bv(following+args[0])), 8)
                s.zf, s.cf = same(value, bv(args[1], 8)), app('bvult', value, bv(args[1], 8))
            elif op in ('je', 'jne', 'ja', 'jae'):
                cond = {'je': s.zf, 'jne': app('not', s.zf),
                        'ja': both(app('not', s.cf), app('not', s.zf)),
                        'jae': app('not', s.cf)}[op]
                branch = s.copy()
                branch.pc = following+args[0]
                branch.path += (cond,)
                self.walk(branch)
                s.path += (app('not', cond),)
            elif op == 'imm32':
                s.regs[args[0]] = bv(args[1])
            elif op == 'syscall':
                if s.syscalls:
                    self.finish(s, 'rejected', reason='More than one syscall')
                    return
                s.syscalls += ({r: s.regs[r] for r in ('rax', 'rdi', 'rsi', 'rdx', 'r10')},)
                s.regs.update(rax='kernel_rax', rcx='kernel_rcx', r11='kernel_r11')
                s.memory = 'memory_after_syscall'
                s.zf, s.cf = 'zf_after_syscall', 'cf_after_syscall'
            elif op == 'cmp_rax_imm':
                s.zf = same(s.regs['rax'], bv(args[0]))
                s.cf = app('bvult', s.regs['rax'], bv(args[0]))
            elif op in ('neg32', 'not32'):
                reg = args[0]
                old = low32(s.regs[reg])
                value = app('bvneg' if op == 'neg32' else 'bvnot', old)
                s.regs[reg] = self.f.define(zext32(value))
                if op == 'neg32':
                    s.zf, s.cf = same(value, bv(0, 32)), app('not', same(old, bv(0, 32)))
            elif op == 'store32_fs_reg':
                base, src = args
                s.memory = self.f.define(write(s.memory, plus('fs_base', s.regs[base]), low32(s.regs[src])), MEM)
            else:
                raise AssertionError('Unimplemented decoded operation '+op)


def build_problem(functions, metadata, mode):
    f = Formula()
    entry = {'errno': '__errno_location', 'tail': 'waitpid', 'wait4': 'wait4', 'waitpid': 'waitpid'}[mode]
    ex = Execution(functions, entry, ('wait4',) if mode == 'waitpid' else (), f)
    i = ex.initial
    slot = plus('load_bias', bv(metadata['tls_slot']))
    tls_offset = plus('module_tls_offset', bv(metadata['tls_symbol_offset']))
    errno = plus('fs_base', tls_offset)
    flag = plus('load_bias', bv(metadata['single_threaded']))
    # These are input/TLS/frame premises, never assumptions about returned RAX.
    f.assume(same(read('memory_before', 'fs_base'), 'fs_base'))
    f.assume(same(read('memory_before', slot), tls_offset))
    f.assume(same(read('memory_before', i['rsp']), 'return_pc'))
    f.assume(same(app('bvand', i['rsp'], bv(15)), bv(8)))
    regions = [(slot, 8), ('fs_base', 8), (i['rsp'], 8), (errno, 4), (flag, 1)]
    for address, size in regions:
        f.assume(app('bvult', address, plus(address, bv(size))))
    for index, (a, an) in enumerate(regions):
        for b, bn in regions[:index]:
            f.assume(disjoint(a, an, b, bn))
    if mode in ('wait4', 'waitpid'):
        f.assume(app('not', same(read('memory_before', flag, 8), bv(0, 8))))
        # Linux syscall external frame: stack return and loader TLS metadata survive.
        # Other memory, including status/rusage output, is unconstrained.
        f.assume(same(read('memory_after_syscall', slot), tls_offset))
        f.assume(same(read('memory_after_syscall', i['rsp']), 'return_pc'))
    good, paths = [], []
    raw_error = app('bvugt', 'kernel_rax', bv(-4096))
    expected_memory = app('ite', raw_error,
                          write('memory_after_syscall', errno, app('bvneg', low32('kernel_rax'))),
                          'memory_after_syscall')
    for n, s in enumerate(ex.ends):
        path = both(*s.path)
        paths.append({'index': n, 'condition': path, 'kind': s.result['kind'],
                      'reason': s.result.get('reason'), 'trace': list(s.trace)})
        if mode == 'errno' and s.result['kind'] == 'return' and not s.syscalls:
            post = both(same(s.regs['rax'], errno), same(s.memory, 'memory_before'),
                        same(s.regs['rsp'], plus(i['rsp'], bv(8))), same(s.result['pc'], 'return_pc'),
                        *[same(s.regs[r], i[r]) for r in REGS if r not in ('rax', 'rsp')])
        elif mode == 'tail' and s.result['kind'] == 'tail' and not s.syscalls:
            post = both(same(s.result['pc'], plus('load_bias', bv(functions['wait4']['address']))),
                        same(s.regs['rcx'], bv(0)), same(s.memory, 'memory_before'),
                        *[same(s.regs[r], i[r]) for r in REGS if r != 'rcx'])
        elif mode in ('wait4', 'waitpid') and s.result['kind'] == 'return' and len(s.syscalls) == 1:
            call = s.syscalls[0]
            expected_rcx = i['rcx'] if mode == 'wait4' else bv(0)
            post = both(same(call['rax'], bv(61)), same(call['rdi'], i['rdi']),
                        same(call['rsi'], i['rsi']), same(call['rdx'], i['rdx']),
                        same(call['r10'], expected_rcx),
                        same(s.regs['rax'], app('ite', raw_error, bv(0xffffffff), 'kernel_rax')),
                        same(s.memory, expected_memory), same(s.result['pc'], 'return_pc'),
                        same(s.regs['rsp'], plus(i['rsp'], bv(8))),
                        *[same(s.regs[r], i[r]) for r in ('rbx', 'rbp', 'r12', 'r13', 'r14', 'r15')])
        else:
            post = 'false'
        good.append(both(path, post))
    # The disjunction covers every terminal path, including rejected instructions.
    violation = app('not', either(*good))
    return f, violation, paths
