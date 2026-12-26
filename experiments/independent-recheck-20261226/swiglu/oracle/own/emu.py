#!/usr/bin/env python3
"""Own concrete emulator for the sm_75 instruction subset used by the SwiGLU kernel, run on the emitted cubin bytes.
Differences from the authors' AnTT model (on purpose): real 64-bit address arithmetic, IMAD.WIDE writes the register
PAIR (Rd,Rd+1), LDG/STG use the 64-bit pair address and a byte-addressed little-endian memory with canaries.
Instructions are atomic (no pipeline/scoreboard timing) - same as the AnTT model, so scheduling is NOT tested here."""
import sys,struct,json; sys.path.insert(0,'own')
import numpy as np, model as M
f32=np.float32
def f2u(v): return int(np.array([v],f32).view(np.uint32)[0])
def u2f(u): return np.array([u&0xffffffff],np.uint32).view(f32)[0]
class Mem:
    def __init__(s): s.b={}; s.writes=[]
    def put32(s,a,u):
        for k in range(4): s.b[a+k]=(u>>(8*k))&255
    def get32(s,a):
        return sum(s.b[a+k]<<(8*k) for k in range(4))   # KeyError = out-of-bounds read
def run_thread(words,cb,mem,ctaid,tidx,maxsteps=64):
    R=[0]*256; P0=False; pc=0; steps=0
    def rd(r): return 0 if r==255 else R[r]
    c32=lambda off: struct.unpack_from('<I',cb,off)[0]
    c64=lambda off: struct.unpack_from('<Q',cb,off)[0]
    while True:
        steps+=1
        if steps>maxsteps: raise RuntimeError('no halt')
        lo,hi=words[pc]; op=lo&0xffff; d=(lo>>16)&255; s1=(lo>>24)&255; s2=(lo>>32)&255; imm=lo>>32; cbo=(lo>>40)*4; body=hi&((1<<40)-1); s3=body&255
        npc=pc+1
        if op==0x7918: pass
        elif op==0x794d: return 'exit',steps
        elif op==0x094d:
            if P0: return 'guard-exit',steps
        elif op==0x7919:
            sr=(body>>8)&255; R[d]={0x25:ctaid,0x21:tidx}[sr]
        elif op==0x7802: R[d]=imm&0xffffffff
        elif op==0x7a02: R[d]=c32(cbo)
        elif op==0x7a24: R[d]=(rd(s1)*c32(cbo)+rd(s3))&0xffffffff
        elif op==0x7a0c: P0=(rd(s1)>=c32(cbo))
        elif op==0x7625:
            v=(rd(s1)*rd(s3)+c64(cbo))&0xffffffffffffffff; R[d]=v&0xffffffff; R[d+1]=v>>32
        elif op==0x7381:
            a=R[s1]|(R[s1+1]<<32); R[d]=mem.get32(a)
        elif op==0x7386:
            a=R[s1]|(R[s1+1]<<32)
            if a not in mem.b: raise RuntimeError('store outside any buffer at %x'%a)
            mem.put32(a,rd(s2)); mem.writes.append(a)
        elif op==0x7a20: R[d]=f2u(M.mul32(u2f(rd(s1)),u2f(c32(cbo))))
        elif op==0x7220: R[d]=f2u(M.mul32(u2f(rd(s1)),u2f(rd(s2))))
        elif op==0x7621: R[d]=f2u(M.add32(u2f(rd(s1)),u2f(c32(cbo))))
        elif op==0x7308:
            fn=(body>>10)&7; v=u2f(rd(s2)); R[d]=f2u({2:M.ex2_cr,4:M.rcp_cr}[fn](np.array([v],f32))[0])
        else: raise RuntimeError('opcode 0x%04x not in the subset'%op)
        pc=npc
def launch(words,x,g,blocks,threads,base_out,base_x,base_g,a=M.A32,b=f32(1.0),guard=64):
    n=len(x); mem=Mem()
    for i in range(n): mem.put32(base_x+4*i,f2u(x[i])); mem.put32(base_g+4*i,f2u(g[i]))
    CAN=0x4640E500  # 12345.25f
    for i in range(-guard,n+guard): mem.put32(base_out+4*i,CAN)
    cb=bytearray(0x184); struct.pack_into('<I',cb,0,threads); struct.pack_into('<QQQ',cb,0x160,base_out,base_x,base_g)
    struct.pack_into('<ffI',cb,0x178,float(a),float(b),n)
    exits={'exit':0,'guard-exit':0}; steps=set()
    for c in range(blocks):
        for t in range(threads):
            how,st=run_thread(words,bytes(cb),mem,c,t); exits[how]+=1; steps.add((how,st))
    out=np.array([mem.get32(base_out+4*i) for i in range(n)],np.uint32).view(f32)
    can_ok=all(mem.get32(base_out+4*i)==CAN for i in list(range(-guard,0))+list(range(n,n+guard)))
    return out,exits,sorted(steps),can_ok,len(mem.writes),len(set(mem.writes))
def words_of(path): 
    raw=open(path,'rb').read(); return [struct.unpack_from('<QQ',raw,1664+16*i) for i in range(24)]
if __name__=='__main__':
    W=words_of(sys.argv[1]); rng=np.random.default_rng(99)
    tot=0; totthreads=0; bad=0; res=[]
    special=np.array([0.0,-0.0,1e-45,-1e-45,1e-39,1.17549435e-38,1e-20,-1e-20,1,-1,20,-20,64,-64,80,-80,88.7,-88.7,-88.73,-90,-104,1000,-1000,3.4e38,-3.4e38,np.inf,-np.inf,np.nan],f32)
    cfgs=[(1,32),(2,32),(31,32),(32,32),(33,32),(127,64),(128,64),(129,128),(255,256),(256,256),(257,256),(1023,256),(1024,1024),(1025,256),(4093,256),(len(special),32),(20000,256),(65537,1024)]
    for n,th in cfgs:
        if n==len(special): x=special.copy(); g=np.ones(n,f32)
        else:
            x=(rng.standard_normal(n)*8).astype(f32); g=(rng.standard_normal(n)*3).astype(f32)
            if n>=127: x[:8]=special[:8]; g[8:14]=np.array([0,-0.0,1e30,-1e30,np.inf,np.nan],f32)
        blocks=(n+th-1)//th+1                                 # one extra block, like the authors' harness
        # 64-bit bases; x base chosen so that base+4*i crosses a 2**32 boundary (carry into the high register)
        base_x=0x7f1200000000-4*(n//2); base_g=0x000300000040; base_out=0x5555ffffff00
        out,exits,steps,can_ok,nw,nuw=launch(W,x,g,blocks,th,base_out,base_x,base_g)
        exp=M.kernel(x,g)
        same=bool((out.view(np.uint32)==exp.view(np.uint32)).all()) or bool(((out.view(np.uint32)==exp.view(np.uint32))|(np.isnan(out)&np.isnan(exp))).all())
        ok=same and can_ok and nw==n and nuw==n and exits['exit']==n and exits['guard-exit']==blocks*th-n and steps==[('exit',20),('guard-exit',6)]
        bad+=0 if ok else 1; tot+=n; totthreads+=blocks*th
        res.append(dict(n=n,threads=th,blocks=blocks,bitwise_equal_to_numpy_model=same,canaries_ok=can_ok,stores=nw,unique_store_addresses=nuw,exits=exits,steps=steps))
        print('n=%-6d threads=%-5d blocks=%-4d bitwise==numpy-model:%s canaries:%s stores=%d unique=%d exits=%s steps=%s'%(n,th,blocks,same,can_ok,nw,nuw,exits,steps))
    print('TOTAL elements',tot,'thread executions',totthreads,'configs',len(cfgs),'failing configs',bad)
    json.dump(dict(total_elements=tot,thread_executions=totthreads,failing=bad,configs=res),open('own/emu_results.json','w'),indent=1)
