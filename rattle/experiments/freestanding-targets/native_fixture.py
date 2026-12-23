#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Assemble/link a genuine x86-64 entry stub without running it or writing disk."""
import json
import os
from pathlib import Path
import subprocess
from target_gate import check, check_x86_handoff, Reject

def run(assembly, linker):
    # Linux memfd is anonymous RAM-backed storage. Never execute the image.
    fds=[]
    def fd(name, contents=b""):
        f=os.memfd_create(name)
        fds.append(f)
        os.write(f,contents)
        os.lseek(f,0,0)
        return f
    def path(f):
        return "/proc/self/fd/"+str(f)
    try:
        obj=fd("entry.obj")
        image=fd("entry.elf")
        script=fd("entry.ld",linker)
        subprocess.run(["as","--64","-o",path(obj),"-"],input=assembly,
                       pass_fds=(obj,),check=True,timeout=10)
        subprocess.run(["ld","-m","elf_x86_64","-T",path(script),"-o",path(image),path(obj)],
                       pass_fds=(script,image,obj),check=True,timeout=10)
        syms=subprocess.run(["nm","-n",path(image)],pass_fds=(image,),
                            capture_output=True,text=True,check=True,timeout=10).stdout
        vals=[int(row.split()[0],16) for row in syms.splitlines()
              if len(row.split())==3 and row.split()[2]=="core_entry"]
        assert len(vals)==1, syms
        os.lseek(image,0,0)
        data=os.read(image,64*1024*1024+1)
        assert len(data)<=64*1024*1024
        report=check(data,"x86_64-bare-none")
        report["handoff"]=check_x86_handoff(data,report,vals[0])
        try:
            check_x86_handoff(data,report,vals[0]+1)
        except Reject:
            pass
        else:
            raise AssertionError("incorrect core address admitted")
        # The same real image must not be accepted for another architecture.
        try:
            check(data,"aarch64-bare-none")
        except Reject:
            pass
        else:
            raise AssertionError("x86 artifact admitted as AArch64")
        report["disassembly"]=subprocess.run(["objdump","-d",path(image)],pass_fds=(image,),
                          capture_output=True,text=True,check=True,timeout=10).stdout
        print(json.dumps(report,indent=2,sort_keys=True))
        return report
    finally:
        for f in fds:
            os.close(f)

if __name__=="__main__":
    here=Path(__file__).resolve().parent
    run((here/"entry_x86.S").read_bytes(),(here/"entry_x86.ld").read_bytes())
