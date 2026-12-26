#!/usr/bin/env python3
import sys,struct; sys.path.insert(0,'own')
import numpy as np, model as M, emu
f32=np.float32
# extend SFU table for mutants
_orig=emu.run_thread
W0=emu.words_of('own/own_swiglu.cubin')
def patch(W,i,lo=None,hi=None):
    W=list(W); l,h=W[i]; W[i]=(lo(l) if lo else l, hi(h) if hi else h); return W
rng=np.random.default_rng(5); n=257; th=256; blocks=3
x=(rng.standard_normal(n)*8).astype(f32); g=(rng.standard_normal(n)*3).astype(f32)
exp=M.kernel(x,g); ref=M.ref64(x,g)
def judge(W,name,expect_detect=True):
    try:
        out,exits,steps,can_ok,nw,nuw=emu.launch(W,x,g,blocks,th,0x5555ffffff00,0x7f1200000000-4*(n//2),0x000300000040)
        bit_eq=bool((out.view(np.uint32)==exp.view(np.uint32)).all())
        tol_ok=bool((np.abs(out.astype(np.float64)-ref)<=3e-7+8e-6*np.abs(ref)).all())
        struct_ok=can_ok and nw==n and nuw==n and exits['exit']==n and steps==[('exit',20),('guard-exit',6)]
        detected=not(bit_eq and struct_ok); why=[]
        if not bit_eq: why.append('outputs differ from model (%d of %d)'%(int((out.view(np.uint32)!=exp.view(np.uint32)).sum()),n))
        if not tol_ok: why.append('outside authors tolerance vs FP64 definition')
        if not can_ok: why.append('canary overwritten')
        if nw!=n or nuw!=n: why.append('stores=%d unique=%d (expected %d)'%(nw,nuw,n))
        if steps!=[('exit',20),('guard-exit',6)]: why.append('step profile %s'%steps)
    except Exception as e:
        detected=True; why=['emulator fault: %s: %s'%(type(e).__name__,str(e)[:70])]
    print('%-46s %s  %s'%(name,'DETECTED' if detected else 'not detected',' ; '.join(why)))
    return detected
# teach the emulator LG2 / RSQ so the mutants run instead of crashing on an unknown function
import math
def lg2(v):
    with np.errstate(all='ignore'): return np.log2(np.asarray(v,f32).astype(np.float64)).astype(f32)
def rsq(v):
    with np.errstate(all='ignore'): return (1.0/np.sqrt(np.asarray(v,f32).astype(np.float64))).astype(f32)
src=open('own/emu.py').read().replace("{2:M.ex2_cr,4:M.rcp_cr}[fn]","{2:M.ex2_cr,3:LG2,4:M.rcp_cr,5:RSQ}[fn]")
ns={'__name__':'emu2'}; exec(compile(src,'emu2','exec'),ns); ns['LG2']=lg2; ns['RSQ']=rsq
class E: pass
emu=E(); emu.launch=ns['launch']
res={}
res['unmodified (control)']=judge(W0,'unmodified cubin (control: must NOT be flagged)',False)
res['ex2_to_lg2']=judge(patch(W0,13,hi=lambda h:(h&~0x1c00)|0xc00),'MUFU.EX2 -> MUFU.LG2 (insn 13)')
res['rcp_to_rsq']=judge(patch(W0,15,hi=lambda h:(h&~0x1c00)|0x1400),'MUFU.RCP -> MUFU.RSQ (insn 15)')
res['gate_to_x']=judge(patch(W0,16,lo=lambda l:(l&~(255<<32))|(2<<32)),'FMUL R8,R2,R4 -> R8,R2,R2 (insn 16, authors mutant)')
res['guard_nop']=judge(patch(W0,5,lo=lambda l:(l&~0xffff)|0x7918),'@P0 EXIT -> NOP (bounds guard removed)')
res['bound_cbank']=judge(patch(W0,4,lo=lambda l:(l&~(0xffffff<<40))|((0x178//4)<<40)),'ISETP bound c[0x180] -> c[0x178]')
res['stg_wrong_reg']=judge(patch(W0,18,lo=lambda l:(l&~(255<<32))|(8<<32)),'STG value R9 -> R8')
res['out_ptr_x']=judge(patch(W0,11,lo=lambda l:(l&~(0xffffff<<40))|((0x168//4)<<40)),'out pointer c[0x160] -> c[0x168] (x buffer)')
res['stride8']=judge(patch(W0,6,lo=lambda l:(l&0xffffffff)|(8<<32)),'MOV R7,4 -> MOV R7,8 (stride)')
res['fadd_cb_a']=judge(patch(W0,14,lo=lambda l:(l&~(0xffffff<<40))|((0x178//4)<<40)),'FADD + c[0x17c](b) -> + c[0x178](a)')
res['fmul_cb_b']=judge(patch(W0,12,lo=lambda l:(l&~(0xffffff<<40))|((0x17c//4)<<40)),'FMUL * c[0x178](a) -> * c[0x17c](b)')
res['final_fmul_dst']=judge(patch(W0,17,lo=lambda l:(l&~(255<<16))|(10<<16)),'FMUL R9,R8,R9 -> R10,R8,R9')
# faults that an atomic-semantics oracle CANNOT see (expected: not detected)
z=judge(patch(patch(W0,16,lo=lambda l:(l&~(255<<16))|(0<<16)),17,lo=lambda l:(l&~(255<<24))|(0<<24)),'superseded schedule: FMUL R0,R2,R4 ; FMUL R9,R0,R9',False)
z2=judge([(lo,hi&((1<<40)-1)) for lo,hi in W0],'ALL 24 scheduling control words zeroed',False)
print('semantic faults detected: %d of %d ; control cubin clean: %s ; scheduling-only changes detected: %d of 2'%(sum(v for k,v in res.items() if k!='unmodified (control)'),len(res)-1,not res['unmodified (control)'],int(z)+int(z2)))
