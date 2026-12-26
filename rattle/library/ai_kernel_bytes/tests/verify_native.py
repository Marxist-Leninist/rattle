#!/usr/bin/env python3
"""Independent native byte/position/frame checks; no timings or speed claims."""
import ctypes
import hashlib
import json
from pathlib import Path
import random
import struct

ROOT = Path(__file__).resolve().parents[1]

def main():
    path = ROOT/'build/libai_kernel_bytes.so'
    build = json.loads((ROOT/'build/build_receipt.json').read_text())
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert build['all_requested_stages_passed']
    assert build['shared_library_sha256'] == digest
    assert [s['stage'] for s in build['steps']] == ['interface','codegen-interface','contracts','theorem','typing','bodies','export','object','imports','shared-image','verdict']
    assert all(s['returncode'] == 0 for s in build['steps'])
    lib = ctypes.CDLL(str(path))
    fn = lib.rattle_write_instruction64
    fn.argtypes = [ctypes.POINTER(ctypes.c_uint8), ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64]
    fn.restype = ctypes.c_uint64
    rng = random.Random(26326)
    count = {'all_byte_values_every_slot_and_position':0,'boundary_pairs':0,'random_full_buffers':0,'invalid_positions':0,'overlapping_writes':0}
    def check(name, pos, low, high, before):
        buf = (ctypes.c_uint8*64).from_buffer_copy(before)
        result = fn(buf,pos,low,high)
        expected = bytearray(before)
        if pos <= 48:
            expected[pos:pos+16] = struct.pack('<QQ',low,high)
            assert result == pos+16
            assert struct.unpack_from('<QQ',bytes(buf),pos) == (low,high)
        else:
            assert result == 0
        assert bytes(buf) == expected, (name,pos,low,high)
        count[name] += 1
        return bytes(buf)
    for pos in range(49):
        before = bytes((i*17+pos*3)&255 for i in range(64))
        for slot in range(16):
            for byte in range(256):
                payload = byte << (8*slot)
                check('all_byte_values_every_slot_and_position',pos,payload&((1<<64)-1),payload>>64,before)
    words = [0,1,255,256,65535,65536,(1<<32)-1,1<<32,1<<63,(1<<64)-1,0x0123456789abcdef,0xfedcba9876543210]
    for pos in range(49):
        for low in words:
            for high in words:
                check('boundary_pairs',pos,low,high,bytes([0xa5])*64)
    for _ in range(4096):
        check('random_full_buffers',rng.randrange(49),rng.getrandbits(64),rng.getrandbits(64),rng.randbytes(64))
    for pos in list(range(49,129))+[255,256,65535,65536,1<<32,(1<<63)-1,1<<63,(1<<64)-1]:
        check('invalid_positions',pos,rng.getrandbits(64),rng.getrandbits(64),rng.randbytes(64))
    for _ in range(128):
        state = rng.randbytes(64)
        for pos in [0,7,31,48,8,16,40,1]:
            state = check('overlapping_writes',pos,rng.getrandbits(64),rng.getrandbits(64),state)
    result = {
        'passed': True, 'shared_library_sha256':digest, 'seed':26326,
        'cases':count, 'total_native_calls':sum(count.values()),
        'oracle':'Python struct.pack/unpack little-endian u64 pairs plus full 64-byte expected buffer',
        'all_success_positions_0_through_48':True, 'every_byte_value_at_every_instruction_slot':True,
        'invalid_positions_leave_full_buffer_unchanged':True, 'performance_measured':False,
    }
    (ROOT/'build/native_verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__ == '__main__':
    main()
