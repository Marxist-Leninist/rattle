#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
import random
import struct
from pathlib import Path
from target_gate import EH, PH, PREFIX, SUFFIX, Reject, check, check_x86_handoff, stack_model

BASE=0x100000
CORE=BASE+0x20
X86="x86_64-bare-none"
ARM="aarch64-bare-none"
COUNTS={"accepted": 0, "rejected": 0, "stack_cases": 0}
def fixture(machine=62):
    data=bytearray(0x3000)
    data[:EH.size] = EH.pack(b"\x7fELF\x02\x01\x01"+b"\0"*9,2,machine,1,BASE,EH.size,0,0,EH.size,PH.size,2,0,0,0)
    data[EH.size:EH.size+PH.size]=PH.pack(1,5,0x1000,BASE,BASE,0x100,0x100,4096)
    data[EH.size+PH.size:EH.size+2*PH.size]=PH.pack(1,6,0x2000,BASE+4096,BASE+4096,0x80,0x1000,4096)
    if machine==62:
        raw=PREFIX+struct.pack("<i",CORE-(BASE+len(PREFIX)+4))+SUFFIX
        data[0x1000:0x1000+len(raw)]=raw
        data[0x1020]=0xc3 # synthetic ordinary return, NOT executed
    else:
        data[0x1000:0x1004]=bytes.fromhex("c0035fd6") # synthetic RET
    return data

def bad(fn, contains):
    try:
        fn()
    except Reject as e:
        assert contains in str(e), (contains,str(e))
        COUNTS["rejected"] += 1
    else:
        raise AssertionError("unexpected admission: "+contains)

def hmut(data, i, v):
    a=list(EH.unpack_from(data)); a[i]=v
    out=bytearray(data); EH.pack_into(out,0,*a); return out

def pmut(data, seg, i, v):
    off=EH.size+seg*PH.size; a=list(PH.unpack_from(data,off)); a[i]=v
    out=bytearray(data); PH.pack_into(out,off,*a); return out

def run():
    x=fixture()
    a=fixture(183)
    xr=check(x,X86)
    ar=check(a,ARM)
    assert xr["formal_proof"] is False and ar["formal_proof"] is False
    assert xr["sha256"] != ar["sha256"]
    assert check_x86_handoff(x,xr,CORE)["core_entry"]==CORE
    COUNTS["accepted"]+=3
    bad(lambda:check(x,ARM),"machine")
    bad(lambda:check(a,X86),"machine")
    bad(lambda:check(x[:20],X86),"short")
    bad(lambda:check(x[:EH.size+PH.size],X86),"truncated")
    bad(lambda:check(hmut(x,1,3),X86),"ET_EXEC")
    bad(lambda:check(hmut(x,5,0),X86),"overlaps")
    bad(lambda:check(hmut(x,10,0),X86),"header form")
    bad(lambda:check(hmut(x,10,65535),X86),"header form")
    bad(lambda:check(hmut(x,4,BASE+4096),X86),"entry")
    bad(lambda:check(hmut(x,4,BASE+0x100),X86),"entry")
    bad(lambda:check(hmut(a,4,BASE+1),ARM),"alignment")
    bad(lambda:check(pmut(a,0,5,3),ARM),"wholly")
    bad(lambda:check(pmut(x,1,0,3),X86),"non-PT_LOAD")
    bad(lambda:check(pmut(x,1,0,2),X86),"non-PT_LOAD")
    bad(lambda:check(pmut(x,0,1,7),X86),"permissions")
    bad(lambda:check(pmut(x,0,5,0x200),X86),"file/memory")
    bad(lambda:check(pmut(x,1,2,0x3000),X86),"exceeds file")
    bad(lambda:check(pmut(x,1,3,BASE+0x2000),X86),"identity")
    bad(lambda:check(pmut(x,0,7,8),X86),"alignment")
    bad(lambda:check(pmut(x,0,6,4097),X86),"overlap")
    bad(lambda:check(pmut(pmut(x,0,3,0),0,4,0),X86),"null page")
    bad(lambda:check(pmut(pmut(x,1,3,1<<32),1,4,1<<32),X86),"bounded")
    bad(lambda:check_x86_handoff(a,ar,CORE),"only defined")
    bad(lambda:check_x86_handoff(x,xr,CORE+1),"target mismatch")
    changed=bytearray(x); changed[0x1000]=0x90
    bad(lambda:check_x86_handoff(changed,xr,CORE),"artifact digest")
    bad(lambda:check_x86_handoff(changed,check(changed,X86),CORE),"unexpected")
    changed=bytearray(x); struct.pack_into("<i",changed,0x1000+len(PREFIX),-(len(PREFIX)+4))
    bad(lambda:check_x86_handoff(changed,check(changed,X86),BASE),"inside")
    changed=bytearray(x); struct.pack_into("<i",changed,0x1000+len(PREFIX),0x1000-(len(PREFIX)+4))
    bad(lambda:check_x86_handoff(changed,check(changed,X86),BASE+4096),"not file-backed RX")
    # Test all low addresses and randomized high addresses independently.
    rng=random.Random(20261223)
    for rsp in list(range(256))+[rng.randrange(1<<32) for _ in range(4096)]:
        align=rsp-(rsp%16)
        base=max(0,rsp-128)
        for budget in (0,8,16,112,128):
            expected=align-8
            good=expected>=base+budget
            try:
                value=stack_model(base,rsp,budget)
            except Reject:
                assert not good
            else:
                assert good and value==expected and value%16==8
                assert value-base>=budget and 8<=rsp-value<=23
            COUNTS["stack_cases"]+=1
    bad(lambda:stack_model(100,99,0),"range")
    bad(lambda:stack_model(0,1<<64,0),"range")
    bad(lambda:stack_model(0,15,0),"no room")
    bad(lambda:stack_model(0,32,25),"budget")
    # An existing real userspace Linux executable is intentionally not admitted.
    if Path("/bin/true").exists():
        bad(lambda:check(Path("/bin/true").read_bytes(),X86),"System V" if Path("/bin/true").read_bytes()[7:9] != b"\x00\x00" else "ET_EXEC")
    print("PASS",COUNTS)

if __name__=="__main__":
    run()
