# SPDX-License-Identifier: Apache-2.0
"""Rebuild all six cubins from the checked Rattle cdylib without a CUDA compiler."""
import ctypes as C
from small_elf import checked_small_image
import json
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'out'


def digest(buf):
    return hashlib.sha256(buf).hexdigest()


def require(condition, label):
    if not condition:
        raise ValueError(label)


def emit():
    library = OUT / 'small_proved.so'
    receipt = json.loads((OUT / 'build_receipt.json').read_text())
    require(receipt['source_sha256']==digest((ROOT/'small.rt').read_bytes()), 'source')
    require(receipt['proved_so_sha256']==digest(library.read_bytes()), 'library')
    require([s['returncode'] for s in receipt['steps']]==[0]*7,'build')
    fn = C.CDLL(str(library)).rattle_emit_small
    fn.argtypes = [C.c_int64, C.c_void_p]
    fn.restype = C.c_uint64
    result = {}
    profiles = json.loads((ROOT / 'small_profiles.json').read_text())
    require(sorted(p['kind'] for p in profiles.values()) == list(range(6)), 'indices')
    for name,p in profiles.items():
        for fill in [0xa5, 0x5a]:
            buf = (C.c_ubyte * 6528)()
            C.memset(buf,fill,len(buf))
            n = fn(p['kind'], C.byref(buf,64))
            require(n == p['length'] and n <= 6400, name)
            require(bytes(buf[:64]+buf[64+n:])==bytes([fill])*(len(buf)-n), 'write bounds')
            text = bytes(buf[64:64+n])
            require(digest(text)==p['text_sha'], 'instruction bytes')
            before, after = bytes.fromhex(p['prefix']), bytes.fromhex(p['suffix'])
            require(len(before)==p['offset'] and digest(before+bytes(n)+after)==p['zero_sha'],'envelope')
            image = checked_small_image(name, before+text+after)
            require(digest(image)==p['cubin_sha'], 'reference')
        (OUT/(name+'.cubin')).write_bytes(image)
        result[name] = dict(text_bytes=n, slots=n//16, sha256=digest(image))
    for i in [-2**63,-1,6,2**63-1]:
        original = bytes(buf)
        require(fn(i,C.byref(buf,64))==0 and bytes(buf)==original,'invalid selector')
    report = dict(cdylib=digest(library.read_bytes()), kernels=result, invalid_selectors=4,
                  canary_patterns=2, all_matched=True)
    (OUT/'emit.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report))


if __name__ == '__main__':
    emit()
