#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Tie verify_warp.py's reduction schedule to six specific sm_75 kernels.

Pass the directory containing small_profiles.json and build/*.cubin.
The disassembler is optional. No CUDA driver or GPU is required.
"""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import re

from verify_shfl import check_disassembly, immediate_word, MASK96
from verify_warp import FULL

# Each chain begins at the indicated .text slot. FMNMX is used for the row
# maximum. FADD is used for both the denominator and the backward dot product.
CHAINS = {
    'rattle_forward_32': (12, 27),
    'rattle_backward_32': (15,),
    'rattle_joint_32': (12, 29, 43),
    'rattle_forward_small': (43, 62),
    'rattle_backward_small': (23,),
    'rattle_joint_small': (46, 68, 84),
}
# Explicitly allow only the observed independent instructions between a
# shuffle and its merge or successive shuffles. Register writes are checked.
GAPS = {
    'rattle_joint_32': {16: (0x078e000b00005a0000047625, {4, 5}),
                        18: (0x001ee9000000000004047381, {4})},
    'rattle_forward_small': {66: (0x078e000f00005a0000027625, {2, 3})},
    'rattle_joint_small': {48: (0x078e000000005a0007047625, {4, 5}),
                           50: (0x001ee9000000000004069381, {6}),
                           51: (0x001ee90000008000040aa381, {10}),
                           93: (0x078e000000005e0007047625, {4, 5})},
}


def require(condition, what):
    if not condition:
        raise ValueError(what)


def guard(name, w):
    # S2R tid, S2R block, SHF.R.U32.HI, LEA (or IMAD),
    # ISETP.GE.U32.AND against the B argument, @P0 EXIT, lane AND.
    delayed = name in ('rattle_forward_small', 'rattle_joint_small')
    tid, bid = (7, 3) if delayed else (3, 5)
    row = 4 if name == 'rattle_joint_small' else 0
    forward = 'forward' in name
    b_arg = 0x170 if forward else 0x178 if 'backward' in name else 0x180
    mad = 0x078e02000000000800007824 if forward else 0x078e18ff0000000000007211
    expected = [
        0x000021000000000000007919 | tid << 16,
        0x000025000000000000007919 | bid << 16,
        0x0001160000000005ff007819 | tid << 64,
        mad | bid << 24 | row << 16,
        0x03f060700000000000007a0c | row << 24 | b_arg << 38,
        0x03800000000000000000094d,
    ]
    for i, word in enumerate(expected, 1):
        require(w[i] == word, f"row guard slot {i} in {name}")
    lane_slot = {'rattle_forward_small': 28, 'rattle_joint_small': 30}.get(name, 7)
    lane = 5 if delayed else 3
    require(w[lane_slot] == (0x078ec0ff0000001f00007812 | tid << 24 | lane << 16), "lane mask")


def check_chains(name, w):
    """Decode the contiguous shuffle/merge subtraces and check register links."""
    guard(name, w)
    imms, merges = [], []
    gaps = GAPS.get(name, {})

    def advance(i, live):
        while i in gaps:
            reference, writes = gaps[i]
            require(w[i] == reference and not live & writes, f"clobber at {i}")
            i += 1
        return i

    for group, i in enumerate(CHAINS[name]):
        maximum = 'backward' not in name and group == 0
        op = 0x078000000000000000007209 if maximum else 0x7221
        acc = (w[i] >> 24) & 255
        for delta in FULL:
            i = advance(i, {acc})
            peer = (w[i] >> 16) & 255
            require(peer != acc and max(peer, acc) < 255, "overlapping registers")
            require(w[i] == immediate_word(peer, acc, delta), f"bad SHFL operand at {i}")
            imms.append((i,peer,acc,delta))
            i = advance(i + 1, {acc, peer})
            dst = (w[i] >> 16) & 255
            require(dst != 255, "discarded merge")
            expected = op | dst << 16 | acc << 24 | peer << 32
            require(w[i] == expected, f"broken merge at {i}")
            merges.append(i)
            acc = dst
            i += 1
    require([row[0] for row in imms] == [i for i, word in enumerate(w) if word & 0xfff == 0xf89],
            "extra or missing immediate shuffle")
    return imms, merges


def ptx_schedule(name, src):
    """Match the supported generated PTX subset. No unknown control-flow ops."""
    _, mode, shape = name.split('_')
    fixed = shape == '32'
    pointers = {'forward': 'x p', 'backward': 'p g dx', 'joint': 'x g p dx'}[mode].split()
    signature = ['.param .u64 a_' + arg for arg in pointers] + ['.param .u32 B']
    if not fixed:
        signature.append('.param .u32 N')
        if mode != 'backward':
            signature.append('.param .u32 causal')
    header, body = src.strip().split('{')
    header_expected = '.version 8.0 .target sm_75 .address_size 64 .visible .entry ' + name
    header_expected += '(' + ','.join(signature) + ') .reqntid 256,1,1'
    require(''.join(header.split()) == ''.join(header_expected.split()), 'unexpected PTX signature')
    require(body.endswith('}'), 'unterminated PTX')
    statements = [''.join(line.split()) for line in body[:-1].split(';') if line.strip()]
    prefix = [
        '.reg.u32tid,bid,warp,row,rows,lane,n,idx,c,eff,h,q', '.reg.u64off,base,addr',
        '.reg.predquit,full,v<2>,t<2>,empty', '.reg.f32x<2>,p<2>,g<2>,dx<2>,m,tmp,s,r',
        'mov.u32tid,%tid.x', 'mov.u32bid,%ctaid.x', 'shr.u32warp,tid,5', 'mad.lo.u32row,bid,8,warp',
        'ld.param.u32rows,[B]', 'setp.ge.u32quit,row,rows', '@quitret', 'and.b32lane,tid,31',
        'mov.u32n,32' if fixed else 'ld.param.u32n,[N]',
        'mad.lo.u32idx,row,n,lane', 'mul.wide.u32off,idx,4',
    ]
    if not fixed:
        prefix.extend(['add.u32h,lane,32', 'setp.lt.u32v0,lane,n', 'setp.lt.u32v1,h,n'])
        if mode != 'backward':
            prefix.extend(['ld.param.u32c,[causal]', 'setp.eq.u32full,c,0', 'max.u32c,c,1',
                           'rem.u32q,row,c', 'add.u32eff,q,1', 'min.u32eff,n,eff',
                           'selp.u32eff,n,eff,full', 'setp.lt.u32t0,lane,eff', 'setp.lt.u32t1,h,eff'])
    require(statements[:len(prefix)] == prefix and statements[-1] == 'ret', 'PTX row/column predicates')
    memory, stages = [], []
    for line in statements[len(prefix):-1]:
        if line.startswith('shfl.'):
            stages.append(line)
        elif re.fullmatch(
                r'(?:max|mul\.rn|sub\.rn|add\.rn|fma\.rn|ex2\.approx\.ftz|rcp\.approx\.ftz|selp)'
                r'\.f32(?:m|s|tmp|r|p[01]|dx[01]),[a-zA-Z0-9,]+', line):
            # Only allow writes to floating-point values outside the audit.
            continue
        elif line in ('setp.eq.f32empty,m,0fFF800000', 'mov.f32m,x0', 'mov.f32s,p0'):
            continue
        else:
            memory.append(line)
    expected = []
    for field in pointers:
        store = field == 'dx' or (field == 'p' and mode != 'backward')
        expected += ['ld.param.u64base,[a_' + field + ']', 'add.u64addr,base,off']
        for i in range(1 if fixed else 2):
            target = field + str(i)
            addr = '[addr]' if i == 0 else '[addr+128]'
            guard = '' if fixed else ('@t' if field == 'x' else '@v') + str(i)
            if store:
                expected.append(guard + 'st.global.f32' + addr + ',' + target)
            else:
                if not fixed:
                    expected.append('mov.f32' + target + (',0fFF800000' if field == 'x' else ',0f00000000'))
                expected.append(guard + 'ld.global.f32' + target + ',' + addr)
    require(memory == expected, 'unrecognized instruction or changed PTX memory schedule')
    groups = {'forward': 'ms', 'joint': 'mss', 'backward': 's'}[mode]
    require(stages == [f'shfl.sync.bfly.b32tmp,{acc},{d},31,0xffffffff' for acc in groups for d in FULL],
            'PTX shuffle stages, clamp or member mask')
    return sum('global.f32' in line for line in memory)


def audit_ptx(folder, name):
    src = (folder / 'build' / (name + '.ptx')).read_text()
    accesses = ptx_schedule(name, src)
    edits = [('bid, 8, warp', 'bid, 7, warp'), ('@quit ret', 'ret'),
             ('0xffffffff', '0xfffffffe'), ('[addr]', '[addr+4]')]
    if name.endswith('_small'):
        edits += [('[addr+128]', '[addr+124]'), ('@v1 st', '@v0 st')]
        if 'backward' not in name:
            edits += [('@t1 ld', '@v1 ld'), ('q,1;', 'q,2;')]
    for before, after in edits:
        require(before in src, 'missing mutant seed')
        try:
            ptx_schedule(name, src.replace(before, after, 1))
        except ValueError:
            continue
        raise RuntimeError(f"PTX change accepted in {name} for {before}")
    return dict(source_sha256=hashlib.sha256(src.encode()).hexdigest(), global_accesses=accesses,
                negative_controls_rejected=len(edits))


def audit(folder, name, profile, binary, source="build"):
    path = folder / source / (name + ".cubin")
    cubin = path.read_bytes()
    start, size = profile["offset"], profile["length"]
    code = cubin[start:start+size]
    digest = hashlib.sha256(cubin).hexdigest()
    require(digest == profile["cubin_sha"] and hashlib.sha256(code).hexdigest() == profile["text_sha"],
            "profile hash mismatch")
    w = [(lo | hi << 64) & MASK96 for lo, hi in struct.iter_unpack("<QQ", code)]
    imms, merges = check_chains(name, w)
    disassembly_count = check_disassembly(path, binary, {"imm": imms}) if binary else None
    # Exercise decoded fields after the hash check. Include all 18 selector /
    # clamp bits, one predication bit, and a bit in each of the two merge inputs.
    cases = [(i, bit) for i, *_ in imms for bit in [12, *range(40,58)]]
    cases.extend((i, bit) for i in merges for bit in (24, 32))
    cases.extend([(3,32), (4,24), (5,24), (6,12)])
    for i, bit in cases:
        bad = w.copy()
        bad[i] ^= 1 << bit
        try:
            check_chains(name, bad)
        except ValueError:
            continue
        raise RuntimeError(f"undetected mutation in {name} slot {i} bit {bit}")
    return dict(sha256=digest, chains=len(CHAINS[name]), xor_schedule=list(FULL),
                shuffle_slots=[i for i, *_ in imms], merge_slots=merges,
                negative_controls_rejected=len(cases), nvdisasm_matches=disassembly_count)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--nvdisasm')
    parser.add_argument('--source', choices=['build', 'out'], default='build')
    parser.add_argument('--ptx', action='store_true', help='also audit build/*.ptx from make_kernels.py')
    args = parser.parse_args()
    profiles = json.loads((args.folder / 'small_profiles.json').read_text())
    require(set(CHAINS) == set(profiles), 'expected six small kernels')
    report = {k: audit(args.folder, k, v, args.nvdisasm, args.source) for k,v in profiles.items()}
    if args.ptx:
        for k, rec in report.items():
            rec["ptx"] = audit_ptx(args.folder, k)
    print(json.dumps(report, indent=2))
