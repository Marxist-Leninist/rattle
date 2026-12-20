#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Fixed basic-block translation validator for this build's rt_child_stop.

The byte templates and transfer semantics are trusted. No instruction is
inferred from a symbol length alone. Both retry edges have cutpoint checks.
"""
from pathlib import Path
from hashlib import sha256
import json, os, sys, subprocess, argparse
from struct import unpack_from
from ledger import Ledger, digest, require
from compose import MONITOR, SOURCE, ROOT
from machine import Image, Imports, both, either, eq, negate, bv

def word(n):
    return bv(n,32)

def neg(n):
    return f"(bvslt {n} {word(0)})"

def nonzero(n):
    return negate(eq(n,word(0)))

def ite(p,a,b):
    return f"(ite {p} {a} {b})"

Z=word(0)
EINVAL=word(22)
# Non-branch prefixes at offsets from the start. ?? denotes an actual decoded
# immediate, independently tested against the contract. Padding has no edge.
BLOCKS={
    0x00:("f30f1efa415455534881ec9000000064488b042528000000488984248800000031c085ff","0f8e"),
    0x2a:("4889f34885f6","0f84"),
    0x36:("8b3689d585f6","0f88"),
    0x42:("4989e4b91000000031c04c89e7f348ab","eb"),
    0x58:("","e8","__errno_location"),
    0x5d:("8b0083f8??","75"),
    0x64:("8b33",""),
    0x66:("b9????????4c89e2bf????????","e8","waitid"),
    0x78:("85c0","78"),
    0x7c:("8b44241085c0","75"),
    0x84:("83fd0119ed83e5??83c5??","eb"),
    0x98:("","e8","__errno_location"),
    0x9d:("8b0083f8??","75"),
    0xa4:("8b334531c031c931c089eabf????????","e8","syscall"),
    0xb9:("85c0","78"),
    0xbd:("31c0",""),
    0xbf:("488b94248800000064482b142528000000","75"),
    0xd2:("4881c4900000005b5d415cc3","ret"),
    0xe0:("b8????????","eb"),
    0xf0:("4189fc","e8","child_reaping_policy"),
    0xf8:("85c0","75"),
    0xfc:("4489e7","e8","child_pidfd_open"),
    0x104:("89c68903f7d885f6","0f89"),
    0x112:("","eb"),
    0x118:("83f8??","75"),
    0x11d:("31c0","eb"),
    0x121:("","e8","__stack_chk_fail"),
}

def decode(image,raw):
    start=image.function("rt_child_stop",".text")[0]
    imports=Imports(image)
    blocks={}
    for pc,(prefix,branch,*name) in BLOCKS.items():
        end=pc+len(prefix)//2
        data=raw[pc:end].hex()
        require(len(data)==len(prefix) and all(a==b or a=="?" for a,b in zip(prefix,data)),
                "unexpected instruction at "+hex(pc))
        target=None
        if branch not in ("","ret"):
            code=bytes.fromhex(branch)
            require(raw[end:end+len(code)]==code,"unreviewed control transfer")
            end+=len(code)
            long=branch=="e8" or len(code)==2
            dist=unpack_from("<i" if long else "<b",raw,end)[0]
            end+=4 if long else 1
            target=end+dist
            if branch=="e8":
                expected=name[0]
                if expected.startswith("child_"):
                    require(image.function(expected,".text")[0]==start+target,"helper target")
                else:
                    require(imports.resolve(start+target)==expected,"PLT target")
            else:
                require(target in BLOCKS,"not a block boundary")
        require(end<=len(raw) and all(not pc<x<end for x in BLOCKS),"bad partition")
        blocks[pc]=(end,target)
    return blocks

def generate(image,raw):
    blocks=decode(image,raw)
    args="pid fd force policy opened we se seen".split()
    lines=["(set-logic QF_BV)"]+[f"(declare-const {x} (_ BitVec 32))" for x in args]
    lines+=["(declare-const null Bool)"]
    for x in ("policy","we","se"):
        lines.append(f"(assert (bvule {x} {word(4095)}))")
    lines.append(f"(assert (bvsge opened {word(-4095)}))")
    # we and se are zero on success, otherwise the positive errno from this
    # invocation. seen is the si_pid returned on success, regardless of
    # earlier contents. Calls release no ownership of the descriptor slot.
    valid=both(f"(bvsgt pid {Z})","(not null)")
    wants=both(valid,neg("fd"))
    acquire=both(wants,eq("policy",Z))
    finalfd=ite(acquire,"opened","fd")
    waitable=both(valid,negate(neg(finalfd)))
    signal=ite(eq("force",Z),word(15),word(9))
    eintr=word(4)
    sends=both(waitable,eq("we",Z),eq("seen",Z))
    expected=ite(negate(valid),EINVAL,
        ite(both(wants,nonzero("policy")),"policy",
        ite(neg(finalfd),f"(bvneg {finalfd})",
        ite(nonzero("we"),"we",ite(nonzero("seen"),Z,ite(eq("se",word(3)),Z,"se"))))))
    def arg32(i):
        return word(unpack_from("<I",raw,i)[0])
    def imm8(i):
        return word(unpack_from("<b",raw,i)[0])
    reached={}
    goals=[]
    ends=[]
    def walk(pc,guard,s,history):
        require(pc not in history and pc in blocks,"unreviewed cycle")
        history=history+(pc,)
        end,dest=blocks[pc]
        reached.setdefault(pc,[]).append(guard)
        def goal(p):
            goals.append(f"(=> {guard} {p})")
        def branch(cond):
            walk(dest,both(guard,cond),s.copy(),history)
            if pc==0x9d:
                require(end==0xa4,"send retry target")
                # Model a cut before the next iteration; never unroll it.
                previous=guard
                on_retry=both(previous,negate(cond))
                ends.append(on_retry)
                goals.append(f"(=> {on_retry} {both(sends,eq('se',eintr),eq(s['ebp'],signal),eq(s['slot'],finalfd))})")
            else:
                walk(end,both(guard,negate(cond)),s.copy(),history)
        def finish(kind):
            ends.append(guard)
            goal(eq(s["slot"],finalfd))
            for flag,model in (("policy",wants),("open",acquire),("wait",waitable),
                               ("send",sends)):
                goal(eq(str(s[flag]).lower(),model))
            if kind=="wait":
                goal(both(waitable,eq("we",eintr),eq(s["esi"],finalfd),eq(s["ebp"],"force")))
            elif kind=="send":
                goal(both(sends,eq("se",eintr),eq(s["ebp"],signal)))
            else:
                goal(both(negate(both(waitable,eq("we",eintr))),
                          negate(both(sends,eq("se",eintr))),eq(s["eax"],expected)))
        if pc==0: return branch(f"(bvsle pid {Z})")
        if pc==0x2a: return branch("null")
        if pc==0x36:
            goal(valid)
            s.update(esi=s["slot"],ebp="force")
            return branch(neg(s["esi"]))
        if pc==0x42:
            # 16 qwords of zeroed siginfo at rsp. With DF clear, the stores
            # end before the canary at rsp+136 in the 144-byte allocation.
            s["info"]=True
        if pc==0x66:
            goal(both(waitable,eq(arg32(pc+1),word(0x1000005)),
                      eq(arg32(pc+9),word(3)),eq(s["esi"],finalfd),
                      eq(s["ebp"],"force"),str(s.get("info",False)).lower()))
            s.update(wait=True,eax=ite(nonzero("we"),word(-1),Z))
        if pc==0x78: return branch(neg(s["eax"]))
        if pc==0x7c:
            s["eax"]="seen"
            return branch(nonzero("seen"))
        if pc==0x5d or pc==0x9d:
            s["eax"]="we" if pc==0x5d else "se"
            return branch(negate(eq(s["eax"],imm8(pc+4))))
        if pc==0x64:
            s["esi"]=s["slot"]
            require(end==0x66,"wait retry target")
            return finish("wait")
        if pc==0x84:
            carry=f"(bvult {s['ebp']} {word(1)})"
            mask=ite(carry,word(-1),Z)
            s["ebp"]=f"(bvadd (bvand {mask} {imm8(pc+7)}) {imm8(pc+10)})"
        if pc==0xa4:
            goal(both(sends,eq(s["slot"],finalfd),eq(s["ebp"],signal),
                      eq(arg32(pc+12),word(424))))
            s.update(send=True,eax=ite(nonzero("se"),word(-1),Z))
        if pc==0xb9: return branch(neg(s["eax"]))
        if pc in (0xbd,0x11d): s["eax"]=Z
        if pc==0xbf:
            # Fixed canary slot and unchanged FS:0x28, preserved by contract.
            return branch("false")
        if pc==0x121:
            goal("false")
            return
        if pc==0xd2: return finish("return")
        if pc==0xe0: s["eax"]=arg32(pc+1)
        if pc==0xf0:
            goal(wants)
            s.update(policy=True,eax="policy")
        if pc==0xf8: return branch(nonzero(s["eax"]))
        if pc==0xfc:
            goal(acquire)
            s.update(open=True,eax="opened")
        if pc==0x104:
            s.update(esi=s["eax"],slot=s["eax"],eax=f"(bvneg {s['eax']})")
            return branch(negate(neg(s["esi"])))
        if pc==0x118: return branch(negate(eq(s["eax"],imm8(pc+2))))
        walk(dest if BLOCKS[pc][1]=="eb" else end,guard,s,history)
    walk(0,"true",dict(slot="fd",policy=False,open=False,wait=False,send=False),())
    goals.append(either(*ends))
    query=lines+["(check-sat)","(push 1)","(assert "+negate(both(*goals))+")","(check-sat)","(pop 1)"]
    for pc in sorted(reached):
        query+=["(push 1)","(assert "+either(*reached[pc])+")","(check-sat)","(pop 1)"]
    return "\n".join(query)+"\n",[(k,blocks[k][0]) for k in sorted(reached)],len(goals)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("elf","ledger","out"):
        p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args()
    ledger=Ledger(a.ledger)
    out=a.out
    out.mkdir(parents=True,exist_ok=False)
    solver=Path(os.environ["Z3"]).resolve(strict=True)
    paths=[a.elf,ROOT.parent/"linux.c",solver,Path(__file__),ROOT/"native_c/machine.py",
           ROOT/"abi/image.py",ledger.path]
    pins=list(map(digest,paths))
    require(pins[:2]==[MONITOR,SOURCE],"unreviewed build")
    image=Image(a.elf.read_bytes())
    _,code,offset=image.function("rt_child_stop",".text")
    runs={}
    def run(name,data,answer):
        query,spans,n=generate(image,data)
        (out/(name+".smt2")).write_text(query)
        r=subprocess.run([solver,"-in","-smt2"],input=query,text=True,capture_output=True,
                         check=True,timeout=30)
        results=r.stdout.split()
        require(not r.stderr and results[:2]==["sat",answer] and len(results)==2+len(spans) and
                set(results)<={"sat","unsat"},"inconclusive "+name)
        (out/(name+".log")).write_text(r.stdout)
        runs[name]=dict(obligations=n,query_sha256=sha256(query.encode()).hexdigest(),outcome=answer)
        return [pair for pair,v in zip(spans,results[2:]) if v=="sat"]
    selected=run("stop",code,"unsat")
    for name,i in {"bad_wait_flags":0x67,"bad_wait_type":0x6f,"bad_signal":0x8e,
                   "wrong_syscall":0xb0,"wrong_esrch":0x11a,"wait_retries":0x61,
                   "send_retries":0xa1,"bad_einval":0xe1}.items():
        bad=bytearray(code)
        bad[i]^=1
        run(name,bytes(bad),"sat")
    bad=bytearray(code)
    bad[0x42]=0
    try:
        generate(image,bad)
    except ValueError as e:
        require("unexpected instruction" in str(e),"wrong failure")
    else:
        raise ValueError("unknown encoding accepted")
    count=ledger.union(selected)
    require(pins==list(map(digest,paths)),"inputs changed")
    receipt=dict(elf_sha256=MONITOR,source_sha256=SOURCE,solver_sha256=pins[2],
                 validator_sha256=pins[3],symbol_bytes=len(code),relative_spans=selected,
                 file_offset=offset,selected_bytes=count,queries=runs,unknown_rejected=True,
                 status="passed_under_block_and_external_contracts",termination_proved=False)
    (out/"summary.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print("Conditional stop coverage",count,len(code))

if __name__=="__main__":
    main()
