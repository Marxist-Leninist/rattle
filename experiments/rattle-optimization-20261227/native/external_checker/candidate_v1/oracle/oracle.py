#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Independent reference oracle for tcb/spec/SPEC.md (NVIDIA sm_75 cubin checker).

Python 3 standard library only.  Run as:  python3 -I oracle.py FILE [FILE ...]
Prints one JSON line per file: {"file": ..., "code": int, "detail": str, "facts": {...}}.
code 0 = accepted.  The check order, codes and fact indices are defined in SPEC.md;
this file is a direct transcription of that text and must be kept in step with it.
"""
import json
import sys

MAXLEN = 65536

# ----------------------------------------------------------------------------- utilities


class Fail(Exception):
    def __init__(self, code, detail=''):
        Exception.__init__(self, code, detail)
        self.code = code
        self.detail = detail


EVALS = None   # optional instrumentation: dict code -> number of evaluations (used by spec tooling only)


def need(cond, code, detail=''):
    if EVALS is not None:
        EVALS[code] = EVALS.get(code, 0) + 1
    if not cond:
        raise Fail(code, detail)


def u16(b, o):
    return b[o] | (b[o + 1] << 8)


def u32(b, o):
    return int.from_bytes(b[o:o + 4], 'little')


def u64(b, o):
    return int.from_bytes(b[o:o + 8], 'little')


def alignup(x, a):
    return (x + a - 1) // a * a


def cstr(b, o):
    e = o
    while b[e] != 0:
        e += 1
    return bytes(b[o:e])


def bits(lo, hi, pos, n):
    """bits [pos, pos+n) of the 128-bit little-endian instruction word (lo = bytes 0..7, hi = bytes 8..15)."""
    w = lo | (hi << 64)
    return (w >> pos) & ((1 << n) - 1)


# ----------------------------------------------------------------------------- constants

SHT_PROGBITS, SHT_SYMTAB, SHT_STRTAB, SHT_NOTE, SHT_NOBITS, SHT_REL = 1, 2, 3, 7, 8, 9
SHT_CUDA_INFO, SHT_CUDA_CALLGRAPH, SHT_CUDA_RELOCINFO = 0x70000000, 0x70000001, 0x7000000b
SHT_OK = (1, 2, 3, 7, 8, 9, 0x70000000, 0x70000001, 0x7000000b)
ENTSIZE = {SHT_SYMTAB: 24, SHT_REL: 16, SHT_CUDA_CALLGRAPH: 8, SHT_CUDA_RELOCINFO: 8}
ALIGN_OK = (1, 4, 8, 16, 128)

EXACT_ROLES = (b'.shstrtab', b'.strtab', b'.symtab', b'.debug_frame', b'.rel.debug_frame', b'.nv.info',
               b'.nv.callgraph', b'.nv.rel.action', b'.nv.constant3', b'.note.nv.tkinfo', b'.note.nv.cuinfo')
REQUIRED_ROLES = (b'.shstrtab', b'.strtab', b'.symtab', b'.debug_frame', b'.rel.debug_frame', b'.nv.info',
                  b'.nv.callgraph', b'.nv.rel.action')
PREFIX_ROLES = (b'.text.', b'.nv.info.', b'.nv.constant0.', b'.nv.constant2.', b'.nv.shared.')

REL_ACTION = bytes.fromhex('73000000000000000000001125000536')
CALLGRAPH = bytes.fromhex('00000000ffffffff00000000feffffff00000000fdffffff00000000fcffffff')
NOTE_NAME = b'NVIDIA Corp\x00'

# .nv.info attribute tables: attr -> (format, size rule, abi restriction)
#   size rule: 'eqN' payload exactly N bytes; 'list' payload 4*n bytes with n >= 1; None for formats 2/3
G_ATTR = {0x2f: (4, 'eq8'), 0x11: (4, 'eq8'), 0x12: (4, 'eq8')}
K_ATTR = {0x0a: (4, 'eq8', None), 0x10: (4, 'eq12', None), 0x17: (4, 'eq12', None), 0x19: (3, None, None),
          0x1b: (3, None, None), 0x1c: (4, 'list', None), 0x1e: (4, 'eq4', None), 0x28: (4, 'list', None),
          0x29: (4, 'list', None), 0x31: (4, 'list', None), 0x36: (4, 'eq4', None), 0x37: (4, 'eq4', None),
          0x4c: (2, None, 8), 0x5f: (3, None, 8), 0x66: (4, 'eq4', 8)}
K_REQUIRED = (0x0a, 0x19, 0x1b, 0x1c, 0x36, 0x37)
K_REQUIRED_ABI8 = (0x5f, 0x66)
CUDA_API_OK = (0x7c, 0x80, 0x81, 0x84)

LOCAL_BASE = (0x183, 0x187)     # LDL, STL   (base opcode = bits [0,9))
SHARED_BASE = (0x184, 0x188)    # LDS, STS

# ----------------------------------------------------------------------------- instruction layouts
# A field is (name, kind, pos, nbits).  kinds: G guard, R register, P predicate (3 bits),
# PN predicate+negation (4 bits: index in the low 3 bits, negation in the top bit),
# C constant-bank word offset (byte offset = 4*value), CB constant-bank number, I 32-bit immediate,
# T branch offset (48-bit two's complement, byte offset = 4*value), B convergence-barrier register,
# SR special register, M shared-memory byte offset (24 bits), U other immediate.
G = ('G', 'G', 12, 4)
RD, RA, RB, RC = ('Rd', 'R', 16, 8), ('Ra', 'R', 24, 8), ('Rb', 'R', 32, 8), ('Rc', 'R', 64, 8)
PD, PQ, PS = ('Pd', 'P', 81, 3), ('Pq', 'P', 84, 3), ('Ps', 'PN', 87, 4)
PB, PC = ('Pb', 'PN', 77, 4), ('Pc', 'PN', 68, 4)
CO, CBK = ('Coff', 'C', 40, 14), ('Cbank', 'CB', 54, 5)
I32 = ('I', 'I', 32, 32)
TGT = ('T', 'T', 34, 48)
MOFF = ('Moff', 'M', 40, 24)

LAYOUTS = {
    0x207: [G, RD, RA, RB, PS],
    0xa12: [G, PD, RD, RA, CO, CBK, RC, ('Lut', 'U', 72, 8), PS],
    0x202: [G, RD, RB], 0x208: [G, RD, RA, RB, PS], 0x209: [G, RD, RA, RB, PS],
    0x20b: [G, PD, PQ, RA, RB, PS], 0x20c: [G, PD, PQ, RA, RB, PS], 0x210: [G, RD, RA, RB, RC],
    0x211: [G, RD, RA, RB, ('Sh', 'U', 75, 5)], 0x212: [G, PD, RD, RA, RB, RC, ('Lut', 'U', 72, 8), PS],
    0x219: [G, RD, RA, RB, RC], 0x220: [G, RD, RA, RB], 0x221: [G, RD, RA, RB], 0x223: [G, RD, RA, RB, RC],
    0x224: [G, RD, RA, RB, RC], 0x227: [G, RD, RA, RB, RC], 0x305: [G, RD, RB], 0x306: [G, RD, RB],
    0x308: [G, RD, RB], 0x348: [G, RB], 0x355: [G, RD, ('Bs', 'B', 24, 4)], 0x381: [G, RD, RA, MOFF],
    0x386: [G, RA, MOFF, RB], 0x388: [G, RA, MOFF, RB], 0x389: [G, PD, RD, RA, RB, RC],
    0x423: [G, RD, RA, RC, I32], 0x424: [G, RD, RA, RC, I32], 0x621: [G, RD, RA, CO, CBK],
    0x623: [G, RD, RA, RC, CO, CBK], 0x624: [G, RD, RA, RC, CO, CBK], 0x625: [G, RD, RA, RC, CO, CBK],
    0x802: [G, RD, I32], 0x803: [G, RD, RA, I32], 0x805: [G, RD], 0x807: [G, RD, RA, I32, PS],
    0x808: [G, RD, RA, I32, PS], 0x809: [G, RD, RA, I32, PS], 0x80a: [G, RD, RA, I32, PS],
    0x80b: [G, PD, PQ, RA, I32, PS], 0x80c: [G, PD, PQ, RA, I32, PS], 0x810: [G, RD, RA, I32, RC],
    0x812: [G, PD, RD, RA, I32, RC, ('Lut', 'U', 72, 8), PS], 0x817: [G, RD, RA, I32, PS],
    0x819: [G, RD, RA, I32, RC], 0x81c: [G, PD, PQ, PS, PB, PC, ('Lut1', 'U', 64, 3), ('Lut1h', 'U', 72, 5)],
    0x820: [G, RD, RA, I32], 0x823: [G, RD, RA, I32, RC], 0x824: [G, RD, RA, I32, RC],
    0x825: [G, RD, RA, I32, RC], 0x918: [G], 0x919: [G, RD, ('SR', 'SR', 72, 8)],
    0x941: [G, ('Bd', 'B', 16, 4)], 0x944: [G, TGT], 0x945: [G, ('Bd', 'B', 16, 4), TGT], 0x947: [G, PS, TGT],
    0x948: [G, I32], 0x94d: [G, PS], 0x950: [G, RA, TGT], 0x984: [G, RD, RA, MOFF],
    0xa02: [G, RD, CO, CBK], 0xa07: [G, RD, RA, CO, CBK, PS], 0xa09: [G, RD, RA, CO, CBK, PS],
    0xa0c: [G, PD, PQ, RA, CO, CBK, PS], 0xa10: [G, RD, RA, CO, CBK, RC], 0xa17: [G, RD, RA, CO, CBK, PS],
    0xa20: [G, RD, RA, CO, CBK], 0xa23: [G, RD, RA, CO, CBK, RC], 0xa24: [G, RD, RA, CO, CBK, RC],
    0xb06: [G, RD, CO, CBK], 0xb1d: [G, ('Bar', 'U', 54, 4)],
    0xf89: [G, PD, RD, RA, ('Lane', 'U', 53, 5), ('Clamp', 'U', 40, 13)],
}

SIZE_REGS = {4: 1, 5: 2, 6: 4}   # memory size code bits [73,76) -> data registers


def reg_width(op12, fname, lo, hi):
    """Number of consecutive 32-bit registers the register field covers (SPEC 'register widths')."""
    if op12 == 0x381:
        if fname == 'Rd':
            return SIZE_REGS.get(bits(lo, hi, 73, 3), 0)
        if fname == 'Ra':
            return 2 if bits(lo, hi, 72, 1) else 1
    if op12 == 0x386:
        if fname == 'Rb':
            return SIZE_REGS.get(bits(lo, hi, 73, 3), 0)
        if fname == 'Ra':
            return 2 if bits(lo, hi, 72, 1) else 1
    if op12 == 0x388 and fname == 'Rb':
        return SIZE_REGS.get(bits(lo, hi, 73, 3), 0)
    if op12 == 0x984 and fname == 'Rd':
        return SIZE_REGS.get(bits(lo, hi, 73, 3), 0)
    if op12 == 0x625 and fname == 'Rd':
        return 2
    if op12 == 0x825 and fname in ('Rd', 'Rc'):
        return 2
    if op12 == 0x805 and fname == 'Rd':
        return 2
    if op12 == 0x950 and fname == 'Ra':
        return 2   # conservative: return address register pair
    return 1


def cbank_width(op12):
    return 8 if op12 == 0x625 else 4


# BEGIN GENERATED FORMS (spec/tools/build_forms.py; do not edit by hand)
# FREE[op12] = layout fields that may vary; all other bits of [0,104) are fixed by the form.
FREE = {
    0x207: ('Rd', 'Ra', 'Rb', 'Ps'),
    0xa12: ('Rd', 'Coff'),
    0x202: ('G', 'Rd', 'Rb'),
    0x208: ('G', 'Rd', 'Ra', 'Rb', 'Ps'),
    0x209: ('Rd', 'Ra', 'Rb'),
    0x20b: ('G', 'Pd', 'Ra', 'Rb', 'Ps'),
    0x20c: ('Pd', 'Ra', 'Rb', 'Ps'),
    0x210: ('G', 'Rd', 'Ra', 'Rb'),
    0x211: ('Rd', 'Ra', 'Rb', 'Sh'),
    0x212: ('G', 'Pd', 'Rd', 'Ra', 'Rb', 'Rc', 'Lut'),
    0x219: ('Rd', 'Ra', 'Rb', 'Rc'),
    0x220: ('G', 'Rd', 'Ra', 'Rb'),
    0x221: ('G', 'Rd', 'Ra', 'Rb'),
    0x223: ('G', 'Rd', 'Ra', 'Rb', 'Rc'),
    0x224: ('G', 'Rd', 'Ra', 'Rb', 'Rc'),
    0x227: ('Rd', 'Ra', 'Rb', 'Rc'),
    0x305: ('Rd', 'Rb'),
    0x306: ('Rd',),
    0x308: ('G', 'Rd', 'Rb'),
    0x348: ('Rb',),
    0x355: ('Bs',),
    0x381: ('G', 'Rd', 'Ra', 'Moff'),
    0x386: ('G', 'Ra', 'Moff', 'Rb'),
    0x388: ('G', 'Ra', 'Moff', 'Rb'),
    0x389: ('Rd', 'Ra', 'Rb', 'Rc'),
    0x423: ('G', 'Rd', 'Ra', 'Rc', 'I'),
    0x424: ('G', 'Rd', 'I'),
    0x621: ('Rd', 'Ra'),
    0x623: ('Rd', 'Ra', 'Rc'),
    0x624: ('Rd', 'Coff'),
    0x625: ('G', 'Rd', 'Ra', 'Rc', 'Coff'),
    0x802: ('Rd', 'I'),
    0x803: ('Rd', 'I'),
    0x805: ('Rd',),
    0x807: ('Rd', 'I'),
    0x808: ('Rd', 'Ra', 'I', 'Ps'),
    0x809: ('Rd', 'Ra', 'I', 'Ps'),
    0x80a: (),
    0x80b: ('G', 'Pd', 'Ra', 'Ps'),
    0x80c: ('Pd', 'Ra', 'I', 'Ps'),
    0x810: ('G', 'Rd', 'Ra', 'I'),
    0x812: ('Pd', 'Rd', 'Ra', 'I', 'Rc', 'Lut'),
    0x817: (),
    0x819: ('G', 'Rd', 'Ra', 'I', 'Rc'),
    0x81c: ('Pd', 'Ps', 'Pb', 'Pc', 'Lut1', 'Lut1h'),
    0x820: ('G', 'Rd', 'Ra'),
    0x823: ('Rd', 'Ra'),
    0x824: ('G', 'Rd', 'Ra', 'I', 'Rc'),
    0x825: ('G', 'Rd', 'Ra', 'Rc'),
    0x918: (),
    0x919: ('Rd',),
    0x941: ('Bd',),
    0x944: ('T',),
    0x945: ('Bd', 'T'),
    0x947: ('G', 'Ps', 'T'),
    0x948: (),
    0x94d: ('G', 'Ps'),
    0x950: ('Ra', 'T'),
    0x984: ('G', 'Rd', 'Ra', 'Moff'),
    0xa02: ('Rd', 'Coff'),
    0xa07: ('Rd', 'Coff'),
    0xa09: ('Rd', 'Coff', 'Ps'),
    0xa0c: ('Pd', 'Ra', 'Coff', 'Ps'),
    0xa10: ('G', 'Rd', 'Ra', 'Coff'),
    0xa17: ('Rd', 'Ra', 'Coff'),
    0xa20: ('Rd', 'Ra', 'Coff'),
    0xa23: ('Rd', 'Ra', 'Coff', 'Rc'),
    0xa24: ('G', 'Rd', 'Ra', 'Coff', 'Rc'),
    0xb06: ('Rd',),
    0xb1d: (),
    0xf89: ('Rd', 'Ra', 'Lane'),
}
# FORMS[id] = (op12, fixed bits [0,64), fixed bits [64,104) (free fields zeroed), name, register widths)
FORMS = [
    (0x202, 0x0000000000000202, 0x0000000f00, 'MOV [202]', {'Rd': 1, 'Rb': 1}),  # 0
    (0x208, 0x0000000000000208, 0x0000000000, 'FSEL [208]', {'Rd': 1, 'Ra': 1, 'Rb': 1}),  # 1
    (0x209, 0x0000000000007209, 0x0007800000, 'FMNMX [209]', {'Rd': 1, 'Ra': 1, 'Rb': 1}),  # 2
    (0x20b, 0x000000000000020b, 0x0000704000, 'FSETP.GT.AND [20b]', {'Ra': 1, 'Rb': 1}),  # 3
    (0x20b, 0x000000000000020b, 0x0000705000, 'FSETP.NE.AND [20b]', {'Ra': 1, 'Rb': 1}),  # 4
    (0x20b, 0x000000000000020b, 0x000071d000, 'FSETP.NEU.FTZ.AND [20b]', {'Ra': 1, 'Rb': 1}),  # 5
    (0x20c, 0x000000000000720c, 0x0000701070, 'ISETP.LT.U32.AND [20c]', {'Ra': 1, 'Rb': 1}),  # 6
    (0x20c, 0x000000000000720c, 0x0000705070, 'ISETP.NE.U32.AND [20c]', {'Ra': 1, 'Rb': 1}),  # 7
    (0x20c, 0x000000000000720c, 0x0000705270, 'ISETP.NE.AND [20c]', {'Ra': 1, 'Rb': 1}),  # 8
    (0x20c, 0x000000000000720c, 0x0000706070, 'ISETP.GE.U32.AND [20c]', {'Ra': 1, 'Rb': 1}),  # 9
    (0x20c, 0x000000000000720c, 0x0000706270, 'ISETP.GE.AND [20c]', {'Ra': 1, 'Rb': 1}),  # 10
    (0x20c, 0x000000000000720c, 0x0000706470, 'ISETP.GE.U32.OR [20c]', {'Ra': 1, 'Rb': 1}),  # 11
    (0x210, 0x0000000000000210, 0x0007ffe1ff, 'IADD3 [210]#1', {'Rd': 1, 'Ra': 1, 'Rb': 1, 'Rc': 1}),  # 12
    (0x210, 0x8000000000000210, 0x0007ffe0ff, 'IADD3 [210]#2', {'Rd': 1, 'Ra': 1, 'Rb': 1, 'Rc': 1}),  # 13
    (0x211, 0x0000000000007211, 0x00078e00ff, 'LEA [211]', {'Rd': 1, 'Ra': 1, 'Rb': 1}),  # 14
    (0x212, 0x0000000000000212, 0x0007800000, 'LOP3.LUT [212]', {'Rd': 1, 'Ra': 1, 'Rb': 1, 'Rc': 1}),  # 15
    (0x219, 0x0000000000007219, 0x0000000600, 'SHF.L.U32 [219]', {'Rd': 1, 'Ra': 1, 'Rb': 1, 'Rc': 1}),  # 16
    (0x219, 0x0000000000007219, 0x0000011600, 'SHF.R.U32.HI [219]', {'Rd': 1, 'Ra': 1, 'Rb': 1, 'Rc': 1}),  # 17
    (0x220, 0x0000000000000220, 0x0000400000, 'FMUL [220]', {'Rd': 1, 'Ra': 1, 'Rb': 1}),  # 18
    (0x220, 0x0000000000000220, 0x0000410000, 'FMUL.FTZ [220]', {'Rd': 1, 'Ra': 1, 'Rb': 1}),  # 19
    (0x221, 0x0000000000000221, 0x0000000000, 'FADD [221]#1', {'Rd': 1, 'Ra': 1, 'Rb': 1}),  # 20
    (0x221, 0x0000000000000221, 0x0000000100, 'FADD [221]#2', {'Rd': 1, 'Ra': 1, 'Rb': 1}),  # 21
    (0x221, 0x0000000000000221, 0x0000010000, 'FADD.FTZ [221]#1', {'Rd': 1, 'Ra': 1, 'Rb': 1}),  # 22
    (0x221, 0x0000000000000221, 0x0000010100, 'FADD.FTZ [221]#2', {'Rd': 1, 'Ra': 1, 'Rb': 1}),  # 23
    (0x221, 0x8000000000000221, 0x0000000000, 'FADD [221]#3', {'Rd': 1, 'Ra': 1, 'Rb': 1}),  # 24
    (0x221, 0x8000000000000221, 0x0000010000, 'FADD.FTZ [221]#3', {'Rd': 1, 'Ra': 1, 'Rb': 1}),  # 25
    (0x221, 0x8000000000000221, 0x0000010100, 'FADD.FTZ [221]#4', {'Rd': 1, 'Ra': 1, 'Rb': 1}),  # 26
    (0x223, 0x0000000000000223, 0x0000000000, 'FFMA [223]', {'Rd': 1, 'Ra': 1, 'Rb': 1, 'Rc': 1}),  # 27
    (0x223, 0x0000000000000223, 0x0000004000, 'FFMA.RM [223]', {'Rd': 1, 'Ra': 1, 'Rb': 1, 'Rc': 1}),  # 28
    (0x223, 0x0000000000000223, 0x0000008000, 'FFMA.RP [223]', {'Rd': 1, 'Ra': 1, 'Rb': 1, 'Rc': 1}),  # 29
    (0x224, 0x0000000000000224, 0x00078e0000, 'IMAD.U32 [224]', {'Rd': 1, 'Ra': 1, 'Rb': 1, 'Rc': 1}),  # 30
    (0x224, 0x0000000000000224, 0x00078e0200, 'IMAD [224]#1', {'Rd': 1, 'Ra': 1, 'Rb': 1, 'Rc': 1}),  # 31
    (0x224, 0x0000000000000224, 0x00078e0a00, 'IMAD [224]#2', {'Rd': 1, 'Ra': 1, 'Rb': 1, 'Rc': 1}),  # 32
    (0x227, 0x0000000000007227, 0x00078e0000, 'IMAD.HI.U32 [227]', {'Rd': 1, 'Ra': 1, 'Rb': 1, 'Rc': 1}),  # 33
    (0x305, 0x0000000000007305, 0x000021f000, 'F2I.FTZ.U32.TRUNC.NTZ [305]', {'Rd': 1, 'Rb': 1}),  # 34
    (0x306, 0x0000000500007306, 0x0000209000, 'I2F.U32.RP [306]', {'Rd': 1, 'Rb': 1}),  # 35
    (0x308, 0x0000000000000308, 0x0000000800, 'MUFU.EX2 [308]', {'Rd': 1, 'Rb': 1}),  # 36
    (0x308, 0x0000000000000308, 0x0000000c00, 'MUFU.LG2 [308]', {'Rd': 1, 'Rb': 1}),  # 37
    (0x308, 0x0000000000000308, 0x0000001000, 'MUFU.RCP [308]', {'Rd': 1, 'Rb': 1}),  # 38
    (0x308, 0x0000000000000308, 0x0000001400, 'MUFU.RSQ [308]', {'Rd': 1, 'Rb': 1}),  # 39
    (0x348, 0x0000000000007348, 0x0003800000, 'WARPSYNC [348]', {'Rb': 1}),  # 40
    (0x355, 0x0000000000ff7355, 0x0000100000, 'BMOV.32.CLEAR [355]', {'Rd': 1}),  # 41
    (0x381, 0x0000000000000381, 0x00001ee900, 'LDG.E.SYS [381]', {'Rd': 1, 'Ra': 2}),  # 42
    (0x381, 0x0000000000000381, 0x00001eeb00, 'LDG.E.64.SYS [381]', {'Rd': 2, 'Ra': 2}),  # 43
    (0x381, 0x0000000000000381, 0x00001eed00, 'LDG.E.128.SYS [381]', {'Rd': 4, 'Ra': 2}),  # 44
    (0x386, 0x0000000000000386, 0x000010e900, 'STG.E.SYS [386]', {'Ra': 2, 'Rb': 1}),  # 45
    (0x386, 0x0000000000000386, 0x000010eb00, 'STG.E.64.SYS [386]', {'Ra': 2, 'Rb': 2}),  # 46
    (0x386, 0x0000000000000386, 0x000010ed00, 'STG.E.128.SYS [386]', {'Ra': 2, 'Rb': 4}),  # 47
    (0x388, 0x0000000000000388, 0x0000000800, 'STS [388]#1', {'Ra': 1, 'Rb': 1}),  # 48
    (0x388, 0x0000000000000388, 0x0000004800, 'STS [388]#2', {'Ra': 1, 'Rb': 1}),  # 49
    (0x389, 0x0c00000000007389, 0x00000e0000, 'SHFL.BFLY [389]', {'Rd': 1, 'Ra': 1, 'Rb': 1, 'Rc': 1}),  # 50
    (0x423, 0x0000000000000423, 0x0000000000, 'FFMA [423]', {'Rd': 1, 'Ra': 1, 'Rc': 1}),  # 51
    (0x424, 0x00000000ff000424, 0x00078e00ff, 'IMAD.U32 [424]', {'Rd': 1, 'Ra': 1, 'Rc': 1}),  # 52
    (0x621, 0x00005f0000007621, 0x0000000000, 'FADD [621]#1', {'Rd': 1, 'Ra': 1}),  # 53
    (0x621, 0x00005f0000007621, 0x0000000100, 'FADD [621]#2', {'Rd': 1, 'Ra': 1}),  # 54
    (0x621, 0x00005f0000007621, 0x0000010000, 'FADD.FTZ [621]', {'Rd': 1, 'Ra': 1}),  # 55
    (0x623, 0x00005f0000007623, 0x0000000000, 'FFMA [623]', {'Rd': 1, 'Ra': 1, 'Rc': 1}),  # 56
    (0x623, 0x00005f0000007623, 0x0000010000, 'FFMA.FTZ [623]', {'Rd': 1, 'Ra': 1, 'Rc': 1}),  # 57
    (0x624, 0x00000000ff007624, 0x00078e00ff, 'IMAD.U32 [624]', {'Rd': 1, 'Ra': 1, 'Rc': 1}),  # 58
    (0x625, 0x0000000000000625, 0x00078e0000, 'IMAD.WIDE.U32 [625]', {'Rd': 2, 'Ra': 1, 'Rc': 1}),  # 59
    (0x802, 0x0000000000007802, 0x0000000f00, 'MOV [802]', {'Rd': 1}),  # 60
    (0x803, 0x00000000ff007803, 0x0000000000, 'P2R [803]', {'Rd': 1, 'Ra': 1}),  # 61
    (0x805, 0x0000000000007805, 0x000001ff00, 'CS2R [805]', {'Rd': 2}),  # 62
    (0x807, 0x00000000ff007807, 0x0004800000, 'SEL [807]', {'Rd': 1, 'Ra': 1}),  # 63
    (0x808, 0x0000000000007808, 0x0000000000, 'FSEL [808]', {'Rd': 1, 'Ra': 1}),  # 64
    (0x809, 0x0000000000007809, 0x0000000000, 'FMNMX [809]', {'Rd': 1, 'Ra': 1}),  # 65
    (0x809, 0x0000000000007809, 0x0000010000, 'FMNMX.FTZ [809]', {'Rd': 1, 'Ra': 1}),  # 66
    (0x80a, 0xff8000000409780a, 0x0003805000, 'FSET.BF.NE.AND [80a]', {'Rd': 1, 'Ra': 1}),  # 67
    (0x80b, 0xff8000000000080b, 0x0000702400, 'FSETP.EQ.OR [80b]', {'Ra': 1}),  # 68
    (0x80b, 0xff8000000000080b, 0x0000705000, 'FSETP.NE.AND [80b]', {'Ra': 1}),  # 69
    (0x80b, 0xff8000000000080b, 0x000070a400, 'FSETP.EQU.OR [80b]', {'Ra': 1}),  # 70
    (0x80b, 0xff8000000000080b, 0x000070d000, 'FSETP.NEU.AND [80b]', {'Ra': 1}),  # 71
    (0x80c, 0x000000000000780c, 0x0000703470, 'ISETP.LE.U32.OR [80c]', {'Ra': 1}),  # 72
    (0x80c, 0x000000000000780c, 0x0000704070, 'ISETP.GT.U32.AND [80c]', {'Ra': 1}),  # 73
    (0x80c, 0x000000000000780c, 0x0000706070, 'ISETP.GE.U32.AND [80c]', {'Ra': 1}),  # 74
    (0x810, 0x0000000000000810, 0x0007ffe0ff, 'IADD3 [810]', {'Rd': 1, 'Ra': 1, 'Rc': 1}),  # 75
    (0x812, 0x0000000000007812, 0x0007800000, 'LOP3.LUT [812]', {'Rd': 1, 'Ra': 1, 'Rc': 1}),  # 76
    (0x817, 0x0000000105057817, 0x0007800000, 'IMNMX.U32 [817]', {'Rd': 1, 'Ra': 1}),  # 77
    (0x819, 0x0000000000000819, 0x0000000600, 'SHF.L.U32 [819]', {'Rd': 1, 'Ra': 1, 'Rc': 1}),  # 78
    (0x819, 0x0000000000000819, 0x0000011600, 'SHF.R.U32.HI [819]', {'Rd': 1, 'Ra': 1, 'Rc': 1}),  # 79
    (0x81c, 0x000000000000781c, 0x0000700000, 'PLOP3.LUT [81c]', {}),  # 80
    (0x820, 0x3fb8aa3b00000820, 0x0000400000, 'FMUL [820]', {'Rd': 1, 'Ra': 1}),  # 81
    (0x823, 0x5f80000000001823, 0x00000000ff, 'FFMA [823]', {'Rd': 1, 'Ra': 1, 'Rc': 1}),  # 82
    (0x824, 0x0000000000000824, 0x00078e0000, 'IMAD.U32 [824]', {'Rd': 1, 'Ra': 1, 'Rc': 1}),  # 83
    (0x824, 0x0000000000000824, 0x00078e0200, 'IMAD [824]#1', {'Rd': 1, 'Ra': 1, 'Rc': 1}),  # 84
    (0x824, 0x0000000000000824, 0x00078e0a00, 'IMAD [824]#2', {'Rd': 1, 'Ra': 1, 'Rc': 1}),  # 85
    (0x825, 0x0000000400000825, 0x00078e0000, 'IMAD.WIDE.U32 [825]', {'Rd': 2, 'Ra': 1, 'Rc': 2}),  # 86
    (0x918, 0x0000000000007918, 0x0000000000, 'NOP [918]', {}),  # 87
    (0x919, 0x0000000000007919, 0x0000002100, 'S2R [919]#1', {'Rd': 1}),  # 88
    (0x919, 0x0000000000007919, 0x0000002500, 'S2R [919]#2', {'Rd': 1}),  # 89
    (0x941, 0x0000000000007941, 0x0003800000, 'BSYNC [941]', {}),  # 90
    (0x944, 0x0000000000007944, 0x0003c00000, 'CALL.REL.NOINC [944]', {}),  # 91
    (0x945, 0x0000000000007945, 0x0003800000, 'BSSY [945]', {}),  # 92
    (0x947, 0x0000000000000947, 0x0000000000, 'BRA [947]', {}),  # 93
    (0x947, 0x0000000200000947, 0x0000000000, 'BRA.DIV [947]', {}),  # 94
    (0x948, 0xffffffff00007948, 0x0003800000, 'WARPSYNC [948]', {}),  # 95
    (0x94d, 0x000000000000094d, 0x0000000000, 'EXIT [94d]', {}),  # 96
    (0x950, 0x0000000000007950, 0x0003c00000, 'RET.REL.NODEC [950]', {'Ra': 2}),  # 97
    (0x984, 0x0000000000000984, 0x0000001800, 'LDS.U [984]#1', {'Rd': 1, 'Ra': 1}),  # 98
    (0x984, 0x0000000000000984, 0x0000005800, 'LDS.U [984]#2', {'Rd': 1, 'Ra': 1}),  # 99
    (0xa02, 0x0000000000007a02, 0x0000000f00, 'MOV [a02]', {'Rd': 1}),  # 100
    (0xa07, 0x0000000006007a07, 0x0000000000, 'SEL [a07]', {'Rd': 1, 'Ra': 1}),  # 101
    (0xa09, 0x0000000000007a09, 0x0000000000, 'FMNMX [a09]', {'Rd': 1, 'Ra': 1}),  # 102
    (0xa09, 0x0000000000007a09, 0x0000010000, 'FMNMX.FTZ [a09]', {'Rd': 1, 'Ra': 1}),  # 103
    (0xa0c, 0x0000000000007a0c, 0x0000701070, 'ISETP.LT.U32.AND [a0c]', {'Ra': 1}),  # 104
    (0xa0c, 0x0000000000007a0c, 0x0000705070, 'ISETP.NE.U32.AND [a0c]', {'Ra': 1}),  # 105
    (0xa0c, 0x0000000000007a0c, 0x0000706070, 'ISETP.GE.U32.AND [a0c]', {'Ra': 1}),  # 106
    (0xa10, 0x0000000000000a10, 0x0007ffe1ff, 'IADD3 [a10]#1', {'Rd': 1, 'Ra': 1, 'Rc': 1}),  # 107
    (0xa10, 0x8000000000000a10, 0x0007ffe0ff, 'IADD3 [a10]#2', {'Rd': 1, 'Ra': 1, 'Rc': 1}),  # 108
    (0xa17, 0x0000000000007a17, 0x0003800000, 'IMNMX.U32 [a17]', {'Rd': 1, 'Ra': 1}),  # 109
    (0xa20, 0x0000000000007a20, 0x0000400000, 'FMUL [a20]', {'Rd': 1, 'Ra': 1}),  # 110
    (0xa20, 0x0000000000007a20, 0x0000410000, 'FMUL.FTZ [a20]', {'Rd': 1, 'Ra': 1}),  # 111
    (0xa23, 0x0000000000007a23, 0x0000000000, 'FFMA [a23]', {'Rd': 1, 'Ra': 1, 'Rc': 1}),  # 112
    (0xa23, 0x0000000000007a23, 0x0000010000, 'FFMA.FTZ [a23]', {'Rd': 1, 'Ra': 1, 'Rc': 1}),  # 113
    (0xa24, 0x0000000000000a24, 0x00078e0200, 'IMAD [a24]', {'Rd': 1, 'Ra': 1, 'Rc': 1}),  # 114
    (0xb06, 0x00005e0000007b06, 0x0000209000, 'I2F.U32.RP [b06]', {'Rd': 1}),  # 115
    (0xb1d, 0x0000000000007b1d, 0x0000000000, 'BAR.SYNC [b1d]', {}),  # 116
    (0xf89, 0x0c001f0000007f89, 0x00000e0000, 'SHFL.BFLY [f89]', {'Rd': 1, 'Ra': 1}),  # 117
    (519, 29191, 0, 'SEL [207] GEMM-v1-118', {'Rd': 1, 'Ra': 1, 'Rb': 1}),
    (528, 528, 134209791, 'IADD3 [210] GEMM-v1-119', {'Rd': 1, 'Ra': 1, 'Rb': 1, 'Rc': 1}),
    (2572, 31244, 7345264, 'ISETP.LT.U32.OR [a0c] GEMM-v1-120', {'Ra': 1}),
    (2578, 4278221330, 126759935, 'LOP3.LUT [a12] GEMM-v1-121', {'Rd': 1, 'Ra': 1, 'Rc': 1}),
    (2822, 104453604670214, 2134016, 'I2F.U32.RP [b06] GEMM-v1-122', {'Rd': 1}),
    (2822, 106652627925766, 2134016, 'I2F.U32.RP [b06] GEMM-v1-123', {'Rd': 1}),
]
# END GENERATED FORMS

FORM_INDEX = {}
for _i, _f in enumerate(FORMS):
    FORM_INDEX[(_f[0], _f[1], _f[2])] = _i


def field_masks(op12):
    lo_m = hi_m = 0
    for f in LAYOUTS[op12]:
        if f[0] in FREE.get(op12, ()):
            m = ((1 << f[3]) - 1) << f[2]
            lo_m |= m & ((1 << 64) - 1)
            hi_m |= m >> 64
    return lo_m, hi_m


BODY_HI = (1 << 40) - 1   # instruction bits [64,104); bits [104,128) are the scheduling/control region


def signature(lo, hi):
    op12 = lo & 0xfff
    if op12 not in LAYOUTS:
        return None
    lm, hm = field_masks(op12)
    return (op12, lo & ~lm & ((1 << 64) - 1), hi & BODY_HI & ~hm)


def decode(lo, hi):
    """returns (form_id, fields) or None for an unknown form."""
    sig = signature(lo, hi)
    if sig is None or sig not in FORM_INDEX:
        return None
    op12 = sig[0]
    fv = {}
    for f in LAYOUTS[op12]:
        fv[f[0]] = bits(lo, hi, f[2], f[3])
    return FORM_INDEX[sig], fv


def branch_target(off, t48):
    """off + 16 + 4*signed48(t48); returns None when negative."""
    if t48 < (1 << 47):
        return off + 16 + 4 * t48
    neg = 4 * ((1 << 48) - t48)
    if neg > off + 16:
        return None
    return off + 16 - neg


# ----------------------------------------------------------------------------- the checker


def check(b):
    """returns (code, detail, model) where model holds parsed tables for fact extraction."""
    L = len(b)
    if L > MAXLEN:
        return 1, 'length %d > 65536' % L, None
    try:
        model = _check(b)
        return 0, '', model
    except Fail as e:
        return e.code, e.detail, None


def _check(b):
    L = len(b)
    M = {}
    # ---------------------------------------------------------------- 1xx ELF header
    need(L >= 64, 101)
    need(b[0:4] == b'\x7fELF', 102)
    need(b[4] == 2, 103)
    need(b[5] == 1, 104)
    need(b[6] == 1, 105)
    need((b[7], b[8]) in ((0x33, 7), (0x41, 8)), 106, 'osabi/abiversion %#x/%d' % (b[7], b[8]))
    abi = b[8]
    M['abi'] = abi
    need(all(x == 0 for x in b[9:16]), 107)
    need(u16(b, 16) == 2, 108)
    need(u16(b, 18) == 190, 109)
    need(u32(b, 20) in ((0x7c, 0x80, 0x81) if abi == 7 else (1,)), 110, 'e_version %#x' % u32(b, 20))
    need(u64(b, 24) == 0, 111)
    phoff, shoff, eflags = u64(b, 32), u64(b, 40), u32(b, 48)
    need(eflags == (0x004b054b if abi == 7 else 0x06004b04), 112, 'e_flags %#x' % eflags)
    need(u16(b, 52) == 64, 113)
    need(u16(b, 54) == 56, 114)
    need(u16(b, 58) == 64, 115)
    phnum, shnum, shstrndx = u16(b, 56), u16(b, 60), u16(b, 62)
    need(2 <= shnum <= 256, 116)
    need(3 <= phnum <= 4, 117)
    need(1 <= shstrndx < shnum, 118)
    need(shoff >= 64 and shoff % 8 == 0 and shoff <= L and 64 * shnum <= L - shoff, 119)
    need(phoff == shoff + 64 * shnum, 120)
    need(L == phoff + 56 * phnum, 121)

    # ---------------------------------------------------------------- 2xx section header table
    S = []
    for i in range(shnum):
        o = shoff + 64 * i
        S.append({'name': u32(b, o), 'type': u32(b, o + 4), 'flags': u64(b, o + 8), 'addr': u64(b, o + 16),
                  'off': u64(b, o + 24), 'size': u64(b, o + 32), 'link': u32(b, o + 40), 'info': u32(b, o + 44),
                  'align': u64(b, o + 48), 'entsize': u64(b, o + 56)})
    need(all(x == 0 for x in b[shoff:shoff + 64]), 201)
    prev_end = 64
    pads = []
    for i in range(1, shnum):
        s = S[i]
        d = 'section %d' % i
        need(s['type'] in SHT_OK, 202, d)
        need(s['addr'] == 0, 203, d)
        need(s['align'] in ALIGN_OK, 204, d)
        need(s['entsize'] == ENTSIZE.get(s['type'], 0), 205, d)
        if s['type'] != SHT_NOBITS:
            need(s['off'] <= L and s['size'] <= L - s['off'], 206, d)
        else:
            need(s['off'] <= L, 206, d)
        need(s['entsize'] == 0 or s['size'] % s['entsize'] == 0, 207, d)
        need(s['off'] == alignup(prev_end, s['align']), 208, d)
        pads.append((prev_end, s['off']))
        prev_end = s['off'] + (s['size'] if s['type'] != SHT_NOBITS else 0)
    need(shoff == alignup(prev_end, 8), 209)
    pads.append((prev_end, shoff))
    for (a, e) in pads:
        need(all(x == 0 for x in b[a:e]), 210, 'padding %#x..%#x' % (a, e))

    # ---------------------------------------------------------------- 3xx names, roles, symbols
    sh = S[shstrndx]
    need(sh['type'] == SHT_STRTAB and sh['size'] >= 1 and b[sh['off']] == 0 and b[sh['off'] + sh['size'] - 1] == 0, 301)
    names = []
    for i in range(shnum):
        need(S[i]['name'] < sh['size'], 302, 'section %d' % i)
        names.append(cstr(b, sh['off'] + S[i]['name']))
    roles = [None] * shnum
    for i in range(1, shnum):
        nm = names[i]
        r = None
        if nm in EXACT_ROLES:
            r = (nm, b'')
        else:
            for p in PREFIX_ROLES:
                if nm.startswith(p):
                    k = nm[len(p):]
                    if len(k) >= 1 and all(0x21 <= c <= 0x7e for c in k):
                        r = (p, k)
                    break
        need(r is not None, 303, 'section %d name %r' % (i, nm))
        roles[i] = r
    for i in range(1, shnum):
        for j in range(i + 1, shnum):
            need(names[i] != names[j], 304, 'sections %d,%d' % (i, j))
    idx = {}
    for i in range(1, shnum):
        if roles[i][1] == b'':
            idx[roles[i][0]] = i
    for r in REQUIRED_ROLES:
        need(r in idx, 305, 'missing %r' % r)
    need(names[shstrndx] == b'.shstrtab', 305, 'e_shstrndx')
    texts = [i for i in range(1, shnum) if roles[i][0] == b'.text.']
    need(len(texts) >= 1, 305, 'no .text')
    has_notes = (b'.note.nv.tkinfo' in idx, b'.note.nv.cuinfo' in idx)
    need(has_notes == ((True, True) if abi == 8 else (False, False)), 306)
    text_of = {}
    for i in texts:
        text_of[roles[i][1]] = i
    for i in range(1, shnum):
        s = S[i]
        r, k = roles[i]
        T, F, A, LK, IN = s['type'], s['flags'], s['align'], s['link'], s['info']
        tx = text_of.get(k) if k else None
        if r in (b'.shstrtab', b'.strtab'):
            ok = T == SHT_STRTAB and F == 0 and A == 1 and LK == 0 and IN == 0
        elif r == b'.symtab':
            ok = T == SHT_SYMTAB and F == 0 and A == 8 and LK == idx[b'.strtab']
        elif r == b'.debug_frame':
            ok = T == SHT_PROGBITS and F == 0 and A == 1 and LK == 0 and IN == 0
        elif r == b'.rel.debug_frame':
            ok = T == SHT_REL and F == 0x40 and A == 8 and LK == idx[b'.symtab'] and IN == idx[b'.debug_frame']
        elif r == b'.nv.info':
            ok = T == SHT_CUDA_INFO and F == 0 and A == 4 and LK == idx[b'.symtab'] and IN == 0
        elif r == b'.nv.callgraph':
            ok = T == SHT_CUDA_CALLGRAPH and F == 0 and A == 4 and LK == idx[b'.symtab'] and IN == 0
        elif r == b'.nv.rel.action':
            ok = T == SHT_CUDA_RELOCINFO and F == 0 and A == 8 and LK == 0 and IN == 0
        elif r == b'.nv.constant3':
            ok = T == SHT_PROGBITS and F == 2 and A in (1, 8) and LK == 0 and IN == 0
        elif r == b'.note.nv.tkinfo':
            ok = T == SHT_NOTE and F == 0x2000000 and A == 4 and LK == 0 and IN == 0
        elif r == b'.note.nv.cuinfo':
            ok = T == SHT_NOTE and F == 0x1000000 and A == 4 and LK == idx[b'.note.nv.tkinfo'] and IN == 0
        elif r == b'.text.':
            ok = T == SHT_PROGBITS and A == 128 and LK == idx[b'.symtab'] and (IN >> 24) >= 1
            if abi == 7:
                ok = ok and F % (1 << 20) == 6 and F // (1 << 20) <= 16
            else:
                ok = ok and F == 6
        elif r == b'.nv.info.':
            ok = T == SHT_CUDA_INFO and F == 0x40 and A == 4 and LK == idx[b'.symtab'] and tx is not None and IN == tx
        elif r in (b'.nv.constant0.', b'.nv.constant2.'):
            ok = T == SHT_PROGBITS and F == 0x42 and A == 4 and LK == 0 and tx is not None and IN == tx
        elif r == b'.nv.shared.':
            ok = T == SHT_NOBITS and F == 0x43 and A in (4, 16) and LK == 0 and tx is not None and IN == tx
        else:
            ok = False
        need(ok, 307, 'section %d %r' % (i, names[i]))
    comp = {}
    for i in range(1, shnum):
        r, k = roles[i]
        if k:
            comp[(r, k)] = i
    for t in texts:
        k = roles[t][1]
        need((b'.nv.info.', k) in comp and (b'.nv.constant0.', k) in comp, 308, 'kernel %r' % k)

    st, ss = S[idx[b'.symtab']], S[idx[b'.strtab']]
    need(ss['size'] >= 1 and b[ss['off']] == 0 and b[ss['off'] + ss['size'] - 1] == 0, 309)
    nsym = st['size'] // 24
    need(1 <= nsym <= 4096, 310)
    need(1 <= st['info'] <= nsym, 311)
    need(all(x == 0 for x in b[st['off']:st['off'] + 24]), 312)
    syms = [None]
    secsym = [0] * shnum
    for k in range(1, nsym):
        o = st['off'] + 24 * k
        nm, info, other, shndx, val, size = u32(b, o), b[o + 4], b[o + 5], u16(b, o + 6), u64(b, o + 8), u64(b, o + 16)
        d = 'symbol %d' % k
        need(nm < ss['size'], 313, d)
        name = cstr(b, ss['off'] + nm)
        bind, typ = info >> 4, info & 15
        need(bind in (0, 1, 2) and typ in (1, 2, 3) and other in (0, 0x10) and (other == 0 or typ == 2), 314, d)
        need(1 <= shndx < shnum, 315, d)
        need((k >= st['info']) == (bind == 1), 316, d)
        if typ == 3:
            need(info == 0x03 and other == 0 and val == 0 and size == 0 and name == names[shndx] and secsym[shndx] == 0, 317, d)
            secsym[shndx] = k
        elif typ == 2:
            need(roles[shndx][0] == b'.text.', 318, d)
            tsz = S[shndx]['size']
            if other == 0x10:
                need(info == 0x12 and val == 0 and size == tsz and name == roles[shndx][1], 318, d)
            else:
                need(info in (0x02, 0x22) and val % 16 == 0 and val < tsz and size >= 16 and size % 16 == 0
                     and size <= tsz - val and len(name) >= 1, 318, d)
        else:
            need(info == 0x01 and other == 0 and roles[shndx][0] == b'.nv.constant3' and size >= 1
                 and val <= S[shndx]['size'] and size <= S[shndx]['size'] - val, 319, d)
        syms.append({'name': name, 'info': info, 'bind': bind, 'type': typ, 'other': other, 'shndx': shndx,
                     'value': val, 'size': size})
    entry_of = {}
    for t in texts:
        e = S[t]['info'] & 0xffffff
        cnt = sum(1 for k in range(1, nsym) if syms[k]['type'] == 2 and syms[k]['other'] == 0x10 and syms[k]['shndx'] == t)
        need(1 <= e < nsym and syms[e]['type'] == 2 and syms[e]['other'] == 0x10 and syms[e]['shndx'] == t and cnt == 1,
             320, 'kernel %r' % roles[t][1])
        entry_of[t] = e
    for i in range(1, shnum):
        if roles[i][0] == b'.nv.constant0.':
            need(secsym[i] != 0, 321, 'section %d' % i)
    funcs = [k for k in range(1, nsym) if syms[k]['type'] == 2]

    # ---------------------------------------------------------------- 4xx relocations, fixed tables
    rs, df = S[idx[b'.rel.debug_frame']], S[idx[b'.debug_frame']]
    D0, DS = df['off'], df['size']
    nrel = rs['size'] // 16
    rels = []
    for j in range(nrel):
        o = rs['off'] + 16 * j
        roff, rinfo = u64(b, o), u64(b, o + 8)
        rtype, rsym = rinfo & 0xffffffff, rinfo >> 32
        d = 'relocation %d' % j
        need(rtype == 2, 401, d)
        need(1 <= rsym < nsym and syms[rsym]['type'] == 2 and syms[rsym]['other'] == 0x10, 402, d)
        need(roff <= DS and 8 <= DS - roff, 403, d)
        rels.append((roff, rsym))
    for j in range(nrel):
        for j2 in range(j + 1, nrel):
            need(rels[j][0] + 8 <= rels[j2][0] or rels[j2][0] + 8 <= rels[j][0], 404, 'relocations %d,%d' % (j, j2))
    addend = []
    for j in range(nrel):
        roff, rsym = rels[j]
        a = u64(b, D0 + roff)
        need(a % 16 == 0 and a < S[syms[rsym]['shndx']]['size'], 405, 'relocation %d' % j)
        addend.append(a)
    rel_at = {}
    for j in range(nrel):
        rel_at[rels[j][0]] = j
    described = [0] * nsym
    used = [False] * nrel
    cies = []
    p = 0
    while p < DS:
        need(DS - p >= 12 and u32(b, D0 + p) == 0xffffffff, 406, 'record at %#x' % p)
        ln = u64(b, D0 + p + 4)
        need(ln >= 8 and ln <= DS - p - 12, 406, 'record at %#x' % p)
        cid = u64(b, D0 + p + 12)
        if cid == 0xffffffffffffffff:
            cies.append((p, p + 20, p + 12 + ln))
        else:
            need(p > 0 and any(c[0] == cid for c in cies) and ln >= 24 and (p + 20) in rel_at, 406, 'FDE at %#x' % p)
            j = rel_at[p + 20]
            used[j] = True
            e = rels[j][1]
            t = syms[e]['shndx']
            inner = [m for m in range(1, nsym) if syms[m]['type'] == 2 and syms[m]['other'] == 0 and syms[m]['shndx'] == t]
            if addend[j] == 0:
                f = e
                rng = min([syms[m]['value'] for m in inner] + [syms[e]['size']])
            else:
                fl = [m for m in inner if syms[m]['value'] == addend[j]]
                need(len(fl) == 1, 406, 'FDE at %#x addend' % p)
                f = fl[0]
                rng = syms[f]['size']
            need(u64(b, D0 + p + 28) == rng, 406, 'FDE range at %#x' % p)
            described[f] += 1
        need(p > 0 or cid == 0xffffffffffffffff, 406, 'first record is not a CIE')
        p += 12 + ln
    need(DS > 0, 406, 'empty .debug_frame')
    for k in funcs:
        need(described[k] == 1, 406, 'function symbol %d FDE count %d' % (k, described[k]))
    for j in range(nrel):
        if not used[j]:
            r = rels[j][0]
            need(addend[j] == 0 and any(a0 <= r and r + 8 <= z0 for (_, a0, z0) in cies), 406, 'relocation %d' % j)
    ra = S[idx[b'.nv.rel.action']]
    need(bytes(b[ra['off']:ra['off'] + ra['size']]) == REL_ACTION, 407)
    cg = S[idx[b'.nv.callgraph']]
    need(bytes(b[cg['off']:cg['off'] + cg['size']]) == CALLGRAPH, 408)

    # ---------------------------------------------------------------- 5xx .nv.info records
    def parse_info(i, kind):
        s = S[i]
        o0, sz = s['off'], s['size']
        p = 0
        recs = []
        while p < sz:
            d = 'section %d record at %#x' % (i, p)
            need(sz - p >= 4, 501, d)
            fmt, at = b[o0 + p], b[o0 + p + 1]
            need(fmt in (2, 3, 4), 502, d)
            if fmt == 4:
                n = u16(b, o0 + p + 2)
                need(n % 4 == 0 and n <= sz - p - 4, 503, d)
                pay = o0 + p + 4
                val = None
                step = 4 + n
            else:
                n = 0
                pay = None
                val = u16(b, o0 + p + 2) if fmt == 3 else b[o0 + p + 2]
                step = 4
            if kind == 'G':
                ok = at in G_ATTR and G_ATTR[at][0] == fmt and n == 8
            else:
                ok = at in K_ATTR and K_ATTR[at][0] == fmt and (K_ATTR[at][2] is None or K_ATTR[at][2] == abi)
                if ok:
                    rule = K_ATTR[at][1]
                    if rule == 'eq4':
                        ok = n == 4
                    elif rule == 'eq8':
                        ok = n == 8
                    elif rule == 'eq12':
                        ok = n == 12
                    elif rule == 'list':
                        ok = n >= 4
                    if fmt == 2:
                        ok = ok and b[o0 + p + 3] == 0
            need(ok, 504, d + ' attr %#x fmt %d size %d' % (at, fmt, n))
            recs.append({'at': at, 'fmt': fmt, 'n': n, 'pay': pay, 'val': val})
            p += step
        return recs

    grecs = parse_info(idx[b'.nv.info'], 'G')
    krecs = {}
    for t in texts:
        krecs[t] = parse_info(comp[(b'.nv.info.', roles[t][1])], 'K')
    gval = {}
    for r in grecs:
        sidx, v = u32(b, r['pay']), u32(b, r['pay'] + 4)
        d = 'global attr %#x sym %d' % (r['at'], sidx)
        if r['at'] == 0x2f:
            need(1 <= sidx < nsym and syms[sidx]['type'] == 2 and syms[sidx]['other'] == 0x10, 505, d)
        else:
            need(1 <= sidx < nsym and syms[sidx]['type'] == 2, 505, d)
        need((r['at'], sidx) not in gval or gval[(r['at'], sidx)] == v, 506, d)
        if r['at'] in (0x11, 0x12):
            need(v == 0, 507, d)
        gval[(r['at'], sidx)] = v
    for k in funcs:
        if syms[k]['other'] == 0x10:
            need((0x2f, k) in gval and (0x11, k) in gval and (0x12, k) in gval, 508, 'entry symbol %d' % k)
        else:
            need((0x11, k) in gval, 508, 'internal symbol %d' % k)
    K = {}
    for t in texts:
        kn = roles[t][1]
        d = 'kernel %r' % kn
        regcount = S[t]['info'] >> 24
        need(gval[(0x2f, entry_of[t])] == regcount, 509, d)
        recs = krecs[t]
        seen = {}
        for r in recs:
            if r['at'] != 0x17:
                need(r['at'] not in seen, 510, d + ' attr %#x' % r['at'])
                seen[r['at']] = r
        for at in K_REQUIRED + (K_REQUIRED_ABI8 if abi == 8 else ()):
            need(at in seen, 511, d + ' attr %#x' % at)
        need(u32(b, seen[0x36]['pay']) == 1, 512, d + ' SW_WAR')
        api = u32(b, seen[0x37]['pay'])
        need(api in CUDA_API_OK, 512, d + ' CUDA_API_VERSION')
        need(seen[0x1b]['val'] == 0xff, 512, d + ' MAXREG_COUNT')
        if 0x1e in seen:
            need(u32(b, seen[0x1e]['pay']) == 0, 512, d + ' CRS_STACK_SIZE')
        if 0x4c in seen:
            need(1 <= seen[0x4c]['val'] <= 16, 512, d + ' NUM_BARRIERS')
        if 0x5f in seen:
            need(seen[0x5f]['val'] == 0, 512, d + ' attr 0x5f')
        if 0x66 in seen:
            need(u32(b, seen[0x66]['pay']) == 3, 512, d + ' attr 0x66')
        reqntid = (0, 0, 0)
        if 0x10 in seen:
            x, y, z = u32(b, seen[0x10]['pay']), u32(b, seen[0x10]['pay'] + 4), u32(b, seen[0x10]['pay'] + 8)
            need(x >= 1 and y >= 1 and z >= 1 and x * y * z <= 1024, 513, d)
            reqntid = (x, y, z)
        tsz = S[t]['size']
        coop = []
        if (0x28 in seen) or (0x29 in seen):
            need((0x28 in seen) and (0x29 in seen) and seen[0x28]['n'] == seen[0x29]['n'], 514, d)
            for q in range(seen[0x29]['n'] // 4):
                w = u32(b, seen[0x29]['pay'] + 4 * q)
                need(w == 0xffffffff or (w >> 24 == 5 and (w & 0xffffff) < 255), 514, d + ' mask regid')
            coop = [u32(b, seen[0x28]['pay'] + 4 * q) for q in range(seen[0x28]['n'] // 4)]
            for q in range(len(coop)):
                need(coop[q] % 16 == 0 and coop[q] < tsz and (q == 0 or coop[q] > coop[q - 1]), 514, d + ' coop offsets')
        exits = [u32(b, seen[0x1c]['pay'] + 4 * q) for q in range(seen[0x1c]['n'] // 4)]
        for q in range(len(exits)):
            need(exits[q] % 16 == 0 and exits[q] < tsz and (q == 0 or exits[q] > exits[q - 1]), 515, d)
        if 0x31 in seen:
            ww = [u32(b, seen[0x31]['pay'] + 4 * q) for q in range(seen[0x31]['n'] // 4)]
            for q in range(len(ww)):
                need(ww[q] % 16 == 0 and ww[q] < tsz and (q == 0 or ww[q] > ww[q - 1]), 516, d)
        K[t] = {'name': kn, 'regcount': regcount, 'seen': seen, 'recs': recs, 'api': api, 'reqntid': reqntid,
                'coop': coop, 'exits': exits, 'entry': entry_of[t]}

    # ---------------------------------------------------------------- 6xx parameters and constant bank
    for t in texts:
        k = K[t]
        kn = k['name']
        d = 'kernel %r' % kn
        c0 = comp[(b'.nv.constant0.', kn)]
        pc = k['seen'][0x0a]['pay']
        psize = k['seen'][0x19]['val']
        need(u32(b, pc) == secsym[c0] and u16(b, pc + 4) == 0x160 and u16(b, pc + 6) == psize, 601, d)
        need(S[c0]['size'] == 0x160 + psize, 602, d)
        need(all(x == 0 for x in b[S[c0]['off']:S[c0]['off'] + S[c0]['size']]), 603, d)
        params = []
        for r in k['recs']:
            if r['at'] == 0x17:
                pidx, pord, poff, pfl = u32(b, r['pay']), u16(b, r['pay'] + 4), u16(b, r['pay'] + 6), u32(b, r['pay'] + 8)
                need(pidx == 0 and pfl % (1 << 18) == 0x1f000 and (pfl >> 18) in (4, 8), 604, d)
                params.append((pord, poff, pfl >> 18))
        n = len(params)
        byord = [None] * n
        for (pord, poff, psz) in params:
            need(pord < n and byord[pord] is None, 605, d)
            byord[pord] = (poff, psz)
        end = 0
        for q in range(n):
            poff, psz = byord[q]
            need(poff % psz == 0 and poff >= end and poff + psz <= psize, 606, d + ' param %d' % q)
            end = poff + psz
        need(psize == end, 607, d)
        need(psize <= 4096, 608, d)
        if (b'.nv.constant2.', kn) in comp:
            need(S[comp[(b'.nv.constant2.', kn)]]['size'] >= 1, 609, d)
        shared = 0
        if (b'.nv.shared.', kn) in comp:
            shared = S[comp[(b'.nv.shared.', kn)]]['size']
            need(1 <= shared <= 49152, 610, d)
        k['params'] = byord
        k['psize'] = psize
        k['c0size'] = S[c0]['size']
        k['shared'] = shared
    if b'.nv.constant3' in idx:
        need(S[idx[b'.nv.constant3']]['size'] >= 1, 611)

    # ---------------------------------------------------------------- 8xx program headers and notes
    nob = [i for i in range(1, shnum) if S[i]['type'] == SHT_NOBITS]
    need(phnum == 3 + (1 if nob else 0), 801)
    P = []
    for q in range(phnum):
        o = phoff + 56 * q
        P.append((u32(b, o), u32(b, o + 4), u64(b, o + 8), u64(b, o + 16), u64(b, o + 24), u64(b, o + 32),
                  u64(b, o + 40), u64(b, o + 48)))
    need(P[0] == (6, 5, phoff, 0, 0, 56 * phnum, 56 * phnum, 8), 802)
    alloc = [i for i in range(1, shnum) if S[i]['type'] != SHT_NOBITS and (S[i]['flags'] & 2)]
    need(len(alloc) >= 1, 803)
    lo_off = min(S[i]['off'] for i in alloc)
    hi_end = max(S[i]['off'] + S[i]['size'] for i in alloc)
    need(P[1] == (1, 5, lo_off, 0, 0, hi_end - lo_off, hi_end - lo_off, 8), 803)
    for i in range(1, shnum):
        s = S[i]
        if s['type'] != SHT_NOBITS and s['size'] > 0:
            inside = s['off'] >= lo_off and s['off'] + s['size'] <= hi_end
            need(inside == bool(s['flags'] & 2), 803, 'section %d' % i)
    if nob:
        need(P[2] == (1, 6, S[nob[0]]['off'], 0, 0, 0, sum(S[i]['size'] for i in nob), 8), 804)
    need(P[phnum - 1] == (1, 5, phoff, 0, 0, 56 * phnum, 56 * phnum, 8), 805)
    if abi == 8:
        tk = S[idx[b'.note.nv.tkinfo']]
        o, n = tk['off'], tk['size']
        ok = n >= 48 and u32(b, o) == 12 and bytes(b[o + 12:o + 24]) == NOTE_NAME and u32(b, o + 8) == 2000
        if ok:
            ds = u32(b, o + 4)
            ok = ds >= 25 and ds <= n - 24 and n - 24 - ds < 4 and all(x == 0 for x in b[o + 24 + ds:o + n])
        if ok:
            dsc = o + 24
            ok = u32(b, dsc) == 2 and u32(b, dsc + 4) == 0
            pool, plen = dsc + 24, ds - 24
            ok = ok and plen >= 1 and b[pool + plen - 1] == 0
            for q in range(2, 6):
                so = u32(b, dsc + 4 * q)
                ok = ok and so < plen
        need(ok, 806)
        cu = S[idx[b'.note.nv.cuinfo']]
        o = cu['off']
        ok = cu['size'] == 32 and u32(b, o) == 12 and u32(b, o + 4) == 8 and u32(b, o + 8) == 1000 and \
            bytes(b[o + 12:o + 24]) == NOTE_NAME and u16(b, o + 24) == 2 and u16(b, o + 26) == 0x4b and \
            all(K[t]['api'] == u32(b, o + 28) for t in texts)
        need(ok, 807)

    # ---------------------------------------------------------------- 7xx .text against metadata
    for t in texts:
        k = K[t]
        kn = k['name']
        d = 'kernel %r' % kn
        s = S[t]
        tsz = s['size']
        need(tsz >= 16 and tsz % 16 == 0, 701, d)
        n = tsz // 16
        words = [(u64(b, s['off'] + 16 * q), u64(b, s['off'] + 16 * q + 8)) for q in range(n)]
        for q in range(n):
            need((words[q][1] >> 62) == 0, 702, d + ' at %#x' % (16 * q))
        internal = [m for m in funcs if syms[m]['shndx'] == t and syms[m]['other'] == 0]
        frame_entry = gval[(0x11, k['entry'])]

        def owner(off):
            for m in internal:
                if syms[m]['value'] <= off < syms[m]['value'] + syms[m]['size']:
                    return m
            return None
        for q in range(n):
            # 507 forces every FRAME_SIZE to 0, so no function of an accepted file may touch local memory
            need((words[q][0] & 0x1ff) not in LOCAL_BASE, 703, d + ' at %#x' % (16 * q))
        for q in range(n):
            if (words[q][0] & 0x1ff) in SHARED_BASE:
                need(k['shared'] > 0, 704, d + ' at %#x' % (16 * q))
        dec = []
        for q in range(n):
            r = decode(*words[q])
            need(r is not None, 705, d + ' at %#x word %016x %016x' % (16 * q, words[q][0], words[q][1]))
            dec.append(r)
        for q in range(n):
            need(dec[q][1]['G'] != 15, 706, d + ' at %#x' % (16 * q))
        maxreg = -1
        for q in range(n):
            fid, fv = dec[q]
            op12 = FORMS[fid][0]
            for f in LAYOUTS[op12]:
                if f[1] == 'R':
                    r = fv[f[0]]
                    if r == 255:
                        continue
                    w = FORMS[fid][4][f[0]]
                    need(w >= 1 and r + w <= 255 and r % w == 0, 707, d + ' at %#x %s' % (16 * q, f[0]))
                    if r + w - 1 > maxreg:
                        maxreg = r + w - 1
        need(maxreg + 3 <= k['regcount'], 708, d + ' max register R%d, regcount %d' % (maxreg, k['regcount']))
        ex = [16 * q for q in range(n) if FORMS[dec[q][0]][0] == 0x94d]
        need(ex == k['exits'], 709, d)
        bars = sorted(set(dec[q][1]['Bar'] for q in range(n) if FORMS[dec[q][0]][0] == 0xb1d))
        if abi == 7:
            declared = s['flags'] >> 20
        else:
            declared = k['seen'][0x4c]['val'] if 0x4c in k['seen'] else 0
        need(declared == ((bars[-1] + 1) if bars else 0), 710, d + ' declared %d used %s' % (declared, bars))
        reads = set()
        for q in range(n):
            fid, fv = dec[q]
            op12 = FORMS[fid][0]
            if 'Coff' in fv:
                o = 4 * fv['Coff']
                w = cbank_width(op12)
                ok = fv['Cbank'] == 0 and o % w == 0 and o + w <= k['c0size']
                if ok and o >= 0x160:
                    ok = any(0x160 + po <= o and o + w <= 0x160 + po + ps for (po, ps) in k['params'])
                need(ok, 711, d + ' at %#x c[%d][%#x]' % (16 * q, fv['Cbank'], o))
                reads.add((o, w))
        for q in range(n):
            fid, fv = dec[q]
            op12 = FORMS[fid][0]
            if op12 in (0x388, 0x984) and fv['Ra'] == 255:
                w = FORMS[fid][4]['Rb' if op12 == 0x388 else 'Rd']
                need(fv['Moff'] + 4 * w <= k['shared'], 712, d + ' at %#x' % (16 * q))
        fstarts = set(syms[m]['value'] for m in internal)
        for q in range(n):
            fid, fv = dec[q]
            op12 = FORMS[fid][0]
            if op12 in (0x944, 0x945, 0x947, 0x950):
                tg = branch_target(16 * q, fv['T'])
                ok = tg is not None and tg % 16 == 0 and tg < tsz
                if op12 == 0x950:
                    ok = ok and tg == 0
                need(ok, 713, d + ' at %#x' % (16 * q))
                if op12 == 0x944:
                    need(tg in fstarts, 714, d + ' at %#x' % (16 * q))
        coopset = set(k['coop'])
        for off in k['coop']:
            need(FORMS[dec[off // 16][0]][0] in (0x389, 0xf89, 0x944), 715, d + ' listed %#x' % off)
        for q in range(n):
            if FORMS[dec[q][0]][0] in (0x389, 0xf89) and owner(16 * q) is None:
                need(16 * q in coopset, 715, d + ' unlisted SHFL at %#x' % (16 * q))
        hist = [0] * len(FORMS)
        for q in range(n):
            hist[dec[q][0]] += 1
        k.update({'n': n, 'maxreg': maxreg, 'bars': bars, 'declared': declared, 'reads': sorted(reads), 'hist': hist,
                  'frame': frame_entry, 'minstack': gval[(0x12, k['entry'])], 'n_internal': len(internal), 'tsz': tsz,
                  'secidx': t})
    M['K'] = [K[t] for t in texts]
    return M


# ----------------------------------------------------------------------------- facts

F_N_KERNELS, F_SECIDX, F_NAMELEN, F_REGCOUNT, F_MAXREG, F_NINSN, F_NEXIT, F_NBARIDS, F_BARCOUNT, F_PARAMSIZE, \
    F_SHARED, F_FRAME, F_NCBREADS, F_NFORMS, F_NPARAMS, F_MINSTACK, F_REQX, F_REQY, F_REQZ, F_ABI, F_API, \
    F_NINTERNAL, F_TEXTSIZE = range(23)
B_EXIT, B_BARID, B_CBOFF, B_CBW, B_HIST, B_NAME, B_POFF, B_PSIZE = 4096, 8192, 12288, 16384, 20480, 24576, 28672, 32768
F_CODE = 65535


def fact(buf, which):
    """SPEC fact(buf, len, which): which = 65536*k + idx."""
    code, _, M = check(buf)
    if which == F_CODE:
        return code
    if code != 0:
        return 0
    kidx, i = which >> 16, which & 0xffff
    if kidx >= len(M['K']):
        return 0
    return kernel_facts(M, kidx).get(i, 0)


def kernel_facts(M, kidx):
    k = M['K'][kidx]
    f = {F_N_KERNELS: len(M['K']), F_SECIDX: k['secidx'], F_NAMELEN: len(k['name']), F_REGCOUNT: k['regcount'],
         F_MAXREG: k['maxreg'] if k['maxreg'] >= 0 else 255, F_NINSN: k['n'], F_NEXIT: len(k['exits']),
         F_NBARIDS: len(k['bars']), F_BARCOUNT: k['declared'], F_PARAMSIZE: k['psize'], F_SHARED: k['shared'],
         F_FRAME: k['frame'], F_NCBREADS: len(k['reads']), F_NFORMS: len(FORMS), F_NPARAMS: len(k['params']),
         F_MINSTACK: k['minstack'], F_REQX: k['reqntid'][0], F_REQY: k['reqntid'][1], F_REQZ: k['reqntid'][2],
         F_ABI: M['abi'], F_API: k['api'], F_NINTERNAL: k['n_internal'], F_TEXTSIZE: k['tsz']}
    for q, e in enumerate(k['exits']):
        f[B_EXIT + q] = e
    for q, e in enumerate(k['bars']):
        f[B_BARID + q] = e
    for q, (o, w) in enumerate(k['reads']):
        f[B_CBOFF + q] = o
        f[B_CBW + q] = w
    for q, c in enumerate(k['hist']):
        f[B_HIST + q] = c
    for q, c in enumerate(k['name']):
        f[B_NAME + q] = c
    for q, (po, ps) in enumerate(k['params']):
        f[B_POFF + q] = po
        f[B_PSIZE + q] = ps
    return f


def named_facts(M, kidx):
    k = M['K'][kidx]
    return {
        'kernel': k['name'].decode('ascii'), 'section_index': k['secidx'], 'regcount': k['regcount'],
        'max_reg_used': k['maxreg'] if k['maxreg'] >= 0 else 255, 'n_instructions': k['n'], 'text_size': k['tsz'],
        'exit_offsets': k['exits'], 'bar_ids_used': k['bars'], 'barrier_count': k['declared'],
        'param_size': k['psize'], 'params': [[po, ps] for (po, ps) in k['params']],
        'cbank_offsets_read': [[o, w] for (o, w) in k['reads']], 'shared_size': k['shared'], 'frame_size': k['frame'],
        'min_stack_size': k['minstack'], 'reqntid': list(k['reqntid']), 'cuda_api_version': k['api'],
        'n_internal_functions': k['n_internal'],
        'opcode_histogram': {FORMS[q][3]: c for q, c in enumerate(k['hist']) if c},
    }


def report(path):
    with open(path, 'rb') as fh:
        buf = fh.read()
    code, detail, M = check(buf)
    out = {'file': path, 'code': code, 'detail': detail, 'facts': {}}
    if code == 0:
        out['facts'] = {'n_kernels': len(M['K']), 'abi': M['abi'], 'kernels': [named_facts(M, q) for q in range(len(M['K']))],
                        'fact_index': {}}
        for q in range(len(M['K'])):
            for i, v in sorted(kernel_facts(M, q).items()):
                out['facts']['fact_index'][str(65536 * q + i)] = v
    out['facts_code'] = code
    return out


def main(argv):
    if len(argv) < 2:
        sys.stderr.write('usage: python3 -I oracle.py FILE...\n')
        return 2
    for p in argv[1:]:
        sys.stdout.write(json.dumps(report(p), sort_keys=True) + '\n')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
