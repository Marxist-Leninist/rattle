# SPDX-License-Identifier: Apache-2.0
"""Check the Huber image that motivated the lane model, without a GPU."""
import ctypes as C
import hashlib
import json
from pathlib import Path
import struct
import sys

EXPECTED = '3cdd88b4d1e5d18bc8907fbb28e39e17c565596044e54afdc32b3abb7323158d'
# Turing instruction pattern: low opcode/predicate, destination, source,
# immediate or constant-bank displacement, high operand fields (no schedule).
# The remaining scheduling bits and file metadata are covered by the image pin.
def cb(offset):
    return offset * 64

PATH = (
    (0x7a02,1,0,cb(40),0xf00),            # MOV R1, stack pointer
    (0x7919,6,0,0,0x2500),                # S2R R6, CTAID.X
    (0x7919,3,0,0,0x2100),                # S2R R3, TID.X
    (0x7a24,6,6,cb(0),0x78e0203),         # IMAD R6, R6, NTID.X, R3
    (0x7a0c,0,6,cb(384),0x3f06070),       # ISETP.GE.U32.AND P0, ... n
    (0x094d,0,0,0,0x3800000),             # @P0 EXIT
    (0x7802,7,0,4,0xf00),                 # MOV R7, 4
    (0x7625,4,6,cb(368),0x78e0007),       # prediction address
    (0x7625,2,6,cb(360),0x78e0007),       # target address
    (0x7381,4,4,0,0x1ee900),              # LDG R4, [R4]
    (0x7381,3,2,0,0x1ee900),              # LDG R3, [R2]
    (0x7625,6,6,cb(352),0x78e0007),       # output address
    (0x7221,0,4,0x80000003,0),            # FADD R0, R4, -R3
    (0x7a09,0,0,cb(376),0x7800000),       # FMNMX, lower bound
    (0x7a09,9,0,cb(380),0x3800000),       # FMNMX, upper bound
    (0x7386,0,6,9,0x10e900),              # STG [R6], R9
    (0x794d,0,0,0,0x3800000),             # EXIT
)


def extract(data):
    if data[:6] != b'\x7fELF\x02\x01' or struct.unpack_from('<H', data, 18)[0] != 190:
        raise ValueError('Expected little-endian CUDA ELF64')
    shoff = struct.unpack_from('<Q',data,40)[0]
    size,count,names = struct.unpack_from('<HHH',data,58)
    if size != 64 or names >= count or shoff+size*count > len(data):
        raise ValueError('Invalid section table')
    sections = [struct.unpack_from('<IIQQQQIIQQ',data,shoff+j*size) for j in range(count)]
    start,length = sections[names][4:6]
    strings = data[start:start+length]
    matches = [header for header in sections
               if strings[header[0]:].split(b'\0',1)[0] == b'.text.rgpu_tensor_f32']
    if len(matches)!=1 or matches[0][1]!=1 or not matches[0][2]&4:
        raise ValueError('Missing or ambiguous executable section')
    start,length = matches[0][4:6]
    if length < 16*len(PATH) or start+length>len(data):
        raise ValueError('Truncated code')
    return data[start:start+16*len(PATH)]


def classify(code):
    events = {}
    pointers = {}
    for i,(lo,hi) in enumerate(struct.iter_unpack('<QQ',code)):
        op,dst,src,imm,fields = lo&65535, (lo>>16)&255, (lo>>24)&255, lo>>32, hi&((1<<40)-1)
        if (op,dst,src,imm,fields) != PATH[i]:
            raise ValueError(f'Unexpected instruction at slot {i}')
        if op == 0x7625:
            pointers[dst] = {cb(368):1,cb(360):2,cb(352):3}[imm]
        elif op in (0x7381,0x7386):
            events[i] = pointers[src]
            if (events[i]==3) != (op==0x7386):
                raise ValueError('Invalid access direction')
    return events


if __name__ == '__main__':
    data = Path(sys.argv[2]).read_bytes()
    code = extract(data)
    events = classify(code)
    if hashlib.sha256(data).hexdigest()!=EXPECTED:
        raise ValueError('Requires the pinned Huber image')
    bad = 0
    for i in range(len(PATH)):
        for bit in range(104):
            modified = bytearray(code)
            modified[i*16+bit//8] ^= 1<<(bit%8)
            try:
                classify(modified)
            except ValueError:
                bad += 1
            else:
                raise RuntimeError((i,bit))
    f = C.CDLL(str(Path(sys.argv[1]).resolve())).sm75_huber_event
    f.argtypes = [C.c_uint64]*4
    f.restype = C.c_uint32
    checked = 0
    for n in (1,31,32,33,127,128,129,255,256,257,2**30+1,2**31-1):
        for t in range(128):
            b=(n-1)//128
            for pc in range(len(PATH)):
                expected = events.get(pc,0) if t<=((n-1)%128) else 0
                if f(b,t,n,pc)!=expected:
                    raise RuntimeError((b,t,n,pc))
                checked += 1
    print(json.dumps({'image_sha256':EXPECTED,'events':events,'slots':len(PATH),
                      'operand_bit_mutations_rejected':bad,'last_block_event_checks':checked},indent=2))
