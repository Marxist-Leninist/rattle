#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Conditional wrapper, C entry and iteration checks on one exact monitor ELF."""
import argparse
import json
import os
from pathlib import Path
import sys

from ledger import Ledger, digest, require
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"abi"), str(ROOT/"native_c")]
from check import ABI, Image, Trace, add, aligned, bv, same
from machine import Proof, eq, plus, both, either
from hashlib import sha256
from struct import unpack_from
import subprocess

MONITOR = "8c9105dd283c8dbe5e58f7ec78d5c9696b89cd08a24d06ada9e5333978f95131"
SOURCE = "69a39446eda3df4e14fc53059b2001bb05588e173c7996dc43a1a0a4c2e4cd37"
VECTORS = [bytes.fromhex(s) for s in ("4863ff","4863f6","4863c0")]

class Frames(Trace):
    def __init__(self,image,op,mutant=None):
        super().__init__(image,op)
        self.mutant = mutant
        self.bounds = []
        self.foreign_count = 0
        self.frames = []
        # Incoming 1024-byte stack, valid upper address, errno outside the
        # entire combined stack. These imply the C model's own conditions.
        self.lines.pop()
        self.input("errno_pointer")
        esp = "errno_pointer"
        for pred in (f"(bvuge in_rsp {bv(8192)})",f"(bvult in_rsp {bv((1<<47)-512)})",
                     f"(bvule in_r15 {add('in_rsp',-1024)})",aligned(esp,4),
                     f"(bvuge {esp} {bv(4096)})",f"(bvult {esp} {bv((1<<47)-512)})",
                     f"(or (bvule {add(esp,4)} {add('in_rsp',-1024)}) (bvuge {esp} {add('in_rsp',8)}))"):
            self.lines.append(f"(assert {pred})")
        self.lines.append("(check-sat)")

    def run(self,wrapper,adapter,veneer,overflow,outer=True):
        self.frames.append(self.reg["rsp"])
        item=wrapper if outer else adapter
        super().run(wrapper,adapter,veneer,overflow,outer)
        self.frames.pop()
        # The rejecting parent decoder must visit every sequential instruction
        # through RET. Each JL is proved untaken and each return is checked.
        addr,code,off=item
        self.bounds.append((off,off+len(code)-(2 if outer else 0)))

    def store(self,address,value,top):
        require(top==self.frames[-1],"unexpected frame")
        # No store can overwrite even the current frame's incoming PC.
        super().store(address,value,top)
        self.goals.append(f"(bvule {add(address,8)} {top})")
        self.goals.append(f"(bvuge {add(address,8)} {address})")

    def load(self,address):
        self.goals.append(f"(bvule {address} {self.frames[-1]})")
        return super().load(address)

    def foreign(self):
        self.foreign_count += 1
        sp=self.reg["rsp"]
        self.c_entry=dict(self.reg)
        # Verify that the saved return PC belongs to the unique adapter CALL.
        addr,code,off=self.image.function("child_process::rt_child_"+self.op+"::adapter")
        veneer,_,_=self.image.resolve("rt_child_"+self.op)
        calls=[i for i in range(len(code)-4) if code[i]==0xe8 and
               addr+i+5+unpack_from("<i",code,i+1)[0]==veneer]
        require(len(calls)==1,"adapter call site")
        pc=addr+calls[0]+5
        self.goals.append(same(self.load(sp),bv(pc+(1 if self.mutant=="pc" else 0))))
        self.goals.extend([aligned(add(sp,8),16), f"(bvuge {sp} {bv(4096)})",
            f"(bvult {sp} {bv((1<<47)-512)})",
            f"(bvuge {add(sp,-512)} {add('in_rsp',-1024)})",
            f"(bvule {add(sp,8)} {self.frames[-1]})",
            f"(or (bvule {add('errno_pointer',4)} {add(sp,-512)}) (bvuge errno_pointer {add(sp,8)}))"])
        # Slots pushed before the last CALL must survive C's private frame.
        for slot,_ in self.stack[:-1]:
            self.goals.append(f"(bvuge {slot} {add(sp,8)})")
        if self.mutant=="pid":
            self.reg["rdi"]=add(self.reg["rdi"],1)
        super().foreign()
        if self.mutant=="return":
            self.reg["rax"]=add(self.reg["rax"],1)

class Preserving(Proof):
    """Lift the C invariant to a symbolic byte of the suspended caller."""
    def __init__(self,image,function,phase,omit_frame=False):
        super().__init__(image,function,phase)
        self.omit=omit_frame
        self.cell=self.var("caller_cell")
        self.assume(both(f"(bvuge {self.cell} {plus(self.rsp0,8)})",
                         f"(bvult {self.cell} {plus(self.rsp0,1032)})",
                         either(f"(bvult {self.cell} {self.errptr})",
                                f"(bvuge {self.cell} {plus(self.errptr,4)})")))
        self.initial=self.read_memory(self.mem0,self.cell,8)

    def foreign_memory(self,state,preserve_errno=False):
        old=state.memory
        super().foreign_memory(state,preserve_errno)
        # Explicit external frame rule, for this arbitrary byte only.
        if not self.omit:
            self.assume(f"(=> {state.guard} (= (select {old} {self.cell}) (select {state.memory} {self.cell})))")

    def invariant(self,state):
        return both(super().invariant(state),eq(self.read_memory(state.memory,self.cell,8),self.initial))

    def finish(self,state):
        self.goal("caller_ownership",eq(self.read_memory(state.memory,self.cell,8),self.initial),state)
        super().finish(state)

def prove(image,out):
    out.mkdir(parents=True,exist_ok=False)
    results={}
    def check(name,query,expected=True):
        (out/(name+".smt2")).write_text(query)
        proc=subprocess.run([os.environ["Z3"],"-in","-smt2"],input=query,
                            text=True,capture_output=True,timeout=420)
        (out/(name+".log")).write_text(proc.stdout+proc.stderr)
        require(proc.returncode==0 and not proc.stderr and
                proc.stdout.split()==["sat","unsat" if expected else "sat"],"solver: "+name)
        results[name]=dict(sha256=sha256(query.encode()).hexdigest(),answers=proc.stdout.split())
        print("checked",name,flush=True)
    spans=[]
    for op in ABI:
        frame=Frames(image,op)
        check(op,frame.query())
        require(frame.foreign_count==1 and len(frame.bounds)==2,"wrapper count")
        spans+=frame.bounds
        addr,code,off=image.function("rt_child_"+op)
        image.resolve("rt_child_"+op)
        spans.append((off,off+len(code)))
        stub=addr+7+unpack_from("<i",code,3)[0]-unpack_from("<I",code,9)[0]
        _,file_offset=image.code(".rattle.imports",stub,6)
        spans.append((file_offset,file_offset+6))
    for bad in ("pc","pid","return"):
        check("corrupt_"+bad,Frames(image,"wait",bad).query(),False)
    for op,phase in (("release","entry"),("wait","entry"),("wait","iteration")):
        proof=Preserving(image,"rt_child_"+op,phase).build()
        check(op+"_"+phase,proof.query())
    negative=Preserving(image,"rt_child_release","entry",True).build()
    check("omit_caller_frame",negative.query("caller_ownership"),False)
    return spans,results

def c_spans(image,receipt):
    require(receipt["status"]=="passed" and receipt["elf_sha256"]==MONITOR and
            receipt["source_sha256"]==SOURCE and receipt["inputs_unchanged_at_finish"] and
            receipt["solver_sha256"]==digest(os.environ["Z3"]) and
            receipt["negative_controls_executed"] and all(r["accepted"] for r in receipt["negative_controls"]),
            "C evidence mismatch")
    bindings={Path(k).name:v for k,v in receipt["inputs"].items()}
    for path in ("native_c/check.py","native_c/machine.py","abi/image.py","../linux.c",
                 "c_lifecycle/proof_spec.py","c_lifecycle/os_contracts.h"):
        require(bindings[Path(path).name]==digest(ROOT/path),"C input mismatch")
    targets=[("rt_child_release","entry"),("rt_child_wait","entry"),("rt_child_wait","iteration")]
    require(len(receipt["proofs"])==len(targets),"C target count")
    spans=[]
    for (function,phase),r in zip(targets,receipt["proofs"]):
        proof=Proof(image,function,phase).build()
        require(r["name"]==function+"_"+phase and r["accepted"] and
                r["answers"]==["sat","unsat"] and
                sha256(proof.query().encode()).hexdigest()==r["query_sha256"] and
                sha256(proof.reachability_query().encode()).hexdigest()==r["reachability_query_sha256"],
                "wrong theorem query")
        response=subprocess.run([os.environ["Z3"],"-in","-smt2"],input=proof.reachability_query(),
                                capture_output=True,text=True,timeout=240,check=True)
        answers=response.stdout.split()
        require(not response.stderr and len(answers)==len(proof.reached) and
                set(answers)<={"sat","unsat"},"inconclusive reachability")
        for pc,answer in zip(sorted(proof.reached),answers):
            if answer=="sat":
                offset=proof.offset+pc-proof.address
                spans.append((offset,offset+proof.instructions[pc].size))
    return spans

def sites(image):
    require(digest(ROOT/"native_antt/summary.json")==
            "fb8632efe2083924c95e7de2cd9e9608245c7727245f04293d0eeb08e0e0c1f0","AnTT snapshot")
    found=[]
    for suffix,indices in (("",(29,39,59)),("::adapter",(57,64,84))):
        _,raw,off=image.function("child_process::rt_child_wait"+suffix)
        expected = VECTORS if suffix else [VECTORS[2]]*3
        require([raw[i:i+3] for i in indices]==expected,"unexpected wait bytes")
        found.extend((off+i,off+i+3) for i in indices)
    return found

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("elf","ledger","c-receipt","out"):
        p.add_argument("--"+key,required=True,type=Path)
    a=p.parse_args()
    os.environ["Z3"]=str(Path(os.environ["Z3"]).resolve(strict=True))
    ledger=Ledger(a.ledger)
    inputs=[a.elf,a.c_receipt,Path(os.environ["Z3"]),ledger.path,Path(__file__),
            ROOT/"abi/check.py",ROOT/"abi/image.py",ROOT/"native_c/machine.py",ROOT.parent/"linux.c"]
    hashes=list(map(digest,inputs))
    raw=a.elf.read_bytes()
    require(sha256(raw).hexdigest()==MONITOR==hashes[0] and hashes[-1]==SOURCE,"wrong build")
    image=Image(raw)
    wrappers,results=prove(image,a.out)
    selected=sites(image)
    c=c_spans(image,json.loads(a.c_receipt.read_bytes()))
    exports=[]
    for op in ABI:
        _,data,off=image.function("rt_child_"+op,".text")
        exports.append((off,off+len(data)))
    total=ledger.union(wrappers+c+selected)
    require(ledger.union(c+exports)==ledger.union(exports)==1076 and ledger.union(c)==161 and
            total==ledger.union(wrappers+c)==ledger.union(wrappers)+ledger.union(c) and
            ledger.union(selected)==18 and ledger.union(wrappers+selected)==ledger.union(wrappers),
            "sets not nested as expected")
    require(hashes==list(map(digest,inputs)),"changed inputs")
    report=dict(status="passed",elf_sha256=MONITOR,c_receipt_sha256=hashes[1],solver_sha256=hashes[2],
        ledger_sha256=ledger.hash,queries=results,wrapper_adapter_import_bytes=ledger.union(wrappers),
        antt_site_bytes=ledger.union(selected),antt_added_bytes=0,
        c_export_bytes=ledger.union(exports),c_reachable_bytes=ledger.union(c),
        distinct_selected_file_offsets=total,all_executable_section_bytes=sum(s[5] for s in image.sections
            if s[2]&6==6 and s[1]==1),whole_native_verdict=False)
    (a.out/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
    print("Selected ELF bytes",total)

if __name__=="__main__":
    main()
