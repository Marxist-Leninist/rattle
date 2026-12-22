# SPDX-License-Identifier: Apache-2.0
"""Exercise the C/Python boundary without a checkpoint, network or GPU."""
from array import array
import ctypes as C
import errno
import json
import os
from pathlib import Path
import random
import struct
import subprocess
import sys
import tempfile
from snapshot import Reader

def ref(x):
    if x & 0x7fffffff > 0x7f800000:
        return 0x7fc0
    h,l = divmod(x,65536)
    return h + (l > 32768 or (l == 32768 and h % 2))

def check(ok,detail):
    if not ok:
        raise AssertionError(detail)

def raises(which,fun,*args,code=None):
    try:
        fun(*args)
    except which as e:
        if code is not None:
            check(e.errno == code, (e,code))
    else:
        raise AssertionError("expected " + which.__name__)

def main(out):
    reader = Reader(out/'libbf16_snapshot.so')
    lib = C.CDLL(str(out/'librattle_pair.so'))
    pack, fits = lib.rt_bf16_pair_v1, lib.rt_bf16_range_v1
    pack.argtypes = (C.c_uint32, C.c_uint32)
    pack.restype = C.c_uint32
    fits.argtypes = (C.c_uint64,)*3
    fits.restype = C.c_uint64
    edges = [0,1,0x7fff,0x8000,0x8001,0x00018000,0x007fffff,0x00800000,
             0x3f808000,0x3f818000,0x7f7fffff,0x7f800000,0x7f800001,
             0x7fc00000,0x80000000,0xff7fffff,0xff800000,0xff800001,0xffffffff]
    rng = random.Random(1639)
    samples = [(a,b) for a in edges for b in edges]
    samples.extend((rng.getrandbits(32),rng.getrandbits(32)) for _ in range(65536))
    for a,b in samples:
        y = pack(a,b)
        check(y == (ref(a) | (ref(b)<<16)),(hex(a),hex(b),hex(y)))
    bounds = [0,1,2,3,4096,2**24,2**32-1,2**32,2**63-1,2**63,2**64-1]
    for n in bounds:
        for start in bounds:
            for size in bounds:
                check(fits(n,start,size)==int(start+size<=n),(n,start,size))
    with tempfile.TemporaryDirectory() as d:
        root = Path(d).resolve()
        p = root/'weights.bin'
        p.write_bytes(b'abcdefgh')
        subprocess.run([out/'test_seals',p],check=True,stdout=subprocess.PIPE)
        p.write_bytes(b'')
        check(not reader.read(p,0,0),'empty')
        raises(OSError,reader.read,p,1,0,code=errno.ERANGE)
        start = 2**32 - 1025
        words = edges + [rng.getrandbits(32) for _ in range(13000)]
        with p.open('wb') as f:
            f.seek(start)
            f.write(struct.pack('<%dI' % len(words),*words))
        expected = array('H',map(ref,words))
        for i,n in [(0,0),(0,1),(0,2),(0,3),(0,4095),(0,4096),(0,4097),(7,8193),
                    (0,len(words)),(len(words)-1,1),(len(words),0)]:
            check(reader.read(p,start+4*i,n)==expected[i:i+n],(i,n))
        end = p.stat().st_size
        raises(OSError,reader.read,p,end-3,1,code=errno.ERANGE)
        raises(OSError,reader.read,p,end+1,0,code=errno.ERANGE)
        raises(OSError,reader.read,root,0,0,code=errno.EINVAL)
        link=root/'symlink'
        link.symlink_to(p)
        raises(OSError,reader.read,link,0,1,code=errno.ELOOP)
        raises(OSError,reader.read,root/'absent',0,1,code=errno.ENOENT)
        for offset,count in [(-1,1),(1,-1),(2**63-1,1),(2**64,0),(0,Reader.MAX_WORDS+1)]:
            raises(ValueError,reader.read,p,offset,count)
        for offset,count in [(True,2),(2.0,1),(1,False),(1,b'2')]:
            raises(TypeError,reader.read,p,offset,count)
        for bad in ['relative','/a\x00b','/'+'a'*4095]:
            raises(ValueError,reader.read,bad,0,0)
        raw = os.fsencode(p)
        guard=(C.c_uint16*1)(0xabcd)
        for off,n,code in [(0,2**62,errno.EFBIG),(2**64-1,1,errno.ERANGE),
                           (end-1,1,errno.ERANGE),(0,Reader.MAX_WORDS+1,errno.EFBIG)]:
            check(reader._read(raw,len(raw)+1,off,guard,n)==code,'native bounds')
            check(guard[0]==0xabcd,'sentinel')
        before=len(os.listdir('/proc/self/fd'))
        for _ in range(64):
            check(reader.read(p,start,3)==expected[:3],'reopen')
            raises(OSError,reader.read,p,end,1,code=errno.ERANGE)
        check(before==len(os.listdir('/proc/self/fd')),'file descriptors')
        # This section of the sparse file is a hole, hence all zero bits.
        window=reader.read(p,0,Reader.MAX_WORDS)
        check(len(window)==Reader.MAX_WORDS and not any(window),'maximum window')
        # Keep the handle entirely in this test. A successful snapshot must
        # outlive both overwriting and truncating the original input.
        op = reader._lib.rt_snapshot_open_region
        op.argtypes=[C.c_char_p,C.c_size_t,C.c_size_t,C.c_size_t,
                     C.POINTER(C.c_size_t),C.POINTER(C.c_size_t)]
        op.restype=C.c_int32
        copy=reader._lib.rt_snapshot_copy
        copy.argtypes=[C.c_size_t,C.c_size_t,C.c_void_p,C.c_size_t]
        copy.restype=C.c_int32
        close=reader._lib.rt_snapshot_close
        close.argtypes=[C.c_size_t]
        close.restype=None
        handle,size=C.c_size_t(),C.c_size_t()
        check(op(raw,len(raw)+1,start,8192,C.byref(handle),C.byref(size))==0,'open region')
        try:
            check(size.value==8192,'size')
            p.write_bytes(b'replacement')
            result=C.create_string_buffer(8192)
            check(copy(handle,0,result,8192)==0,'read after truncation')
            check(result.raw==struct.pack('<2048I',*words[:2048]),'snapshot changed')
            check(copy(handle,8192,result,1)==errno.EINVAL,'overread')
        finally:
            close(handle)
    print(json.dumps(dict(pairs=len(samples),ranges=len(bounds)**3,region_words=len(words),
                          sparse_file_bytes=end,max_input_bytes=Reader.MAX_WORDS*4,
                          mutation_isolated=True,fd_delta=0,passed=True),sort_keys=True))

if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve(strict=True))
