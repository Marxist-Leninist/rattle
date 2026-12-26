#!/usr/bin/env python3
# Independent re-emission of the sm_75 cubins from the PUBLISHED Rattle source text only.
# (my own transcription of the emitter layout; no authors' binary is used here)
import re,hashlib,json,struct,sys,os
SRC=open(sys.argv[1],encoding='utf-8').read()
OUTDIR=sys.argv[2]
def arr(name,n):
    m=re.search(r'const %s: \[u8; %d\] = \[(.*?)\];'%(name,n),SRC,re.S)
    v=[int(x) for x in re.findall(r'\d+',m.group(1))]
    assert len(v)==n,(name,len(v)); return bytes(v)
H1=arr('HDR_PART1',909);H2=arr('HDR_PART2',186);H3=arr('HDR_PART3',70);SUF=arr('ELF_SUFFIX',936)
def num(s):
    s=s.strip(); return int(s,16) if s.lower().startswith('0x') else int(s)
def imm_word(op,rd,rs,imm):
    assert op<65536 and rd<256 and rs<256 and imm<2**32; return op+rd*65536+rs*16777216+imm*4294967296
def const_word(op,rd,rs,cb):
    assert op<65536 and rd<256 and rs<256 and cb<1024 and cb%4==0; return op+rd*65536+rs*16777216+(cb//4)*1099511627776
def fadd_neg_word(op,rd,rs,rs2,neg):
    assert neg<=1; return op+rd*65536+rs*16777216+rs2*4294967296+neg*9223372036854775808
def top_word(ctrl,body):
    assert ctrl<16777216 and body<1099511627776; return ctrl*1099511627776+body
F={'imm_word':imm_word,'const_word':const_word,'fadd_neg_word':fadd_neg_word,'top_word':top_word}
def fn_body(name):
    m=re.search(r'\nfn %s\(.*?\n\{\n(.*?)\n\}\n'%re.escape(name),SRC,re.S)
    assert m,name; return m.group(1)
def words_of(name,env=None):
    b=fn_body(name); ws=[]
    for f,args in re.findall(r'\b(imm_word|const_word|fadd_neg_word|top_word)\(([^)]*)\)',b):
        a=[(env[x.strip()] if env and x.strip() in env else num(x)) for x in args.split(',')]
        ws.append(F[f](*a))
    assert len(ws)%2==0; return [(ws[i],ws[i+1]) for i in range(0,len(ws),2)]
def insn_bytes(ws): return b''.join(struct.pack('<QQ',lo,hi) for lo,hi in ws)
PROLOGUE=words_of('put_parallel_prologue'); assert len(PROLOGUE)==6
NOP=(imm_word(0x7918,0,0,0),top_word(0x000fc0,0))
def epilogue(ctrl): 
    e=words_of('put_parallel_epilogue_ctrl',{'stg_ctrl':ctrl}); assert len(e)==3; return e
def build(body,stg_ctrl,nops):
    exit_slot=6+len(body)+1
    out=H1+bytes([exit_slot*4-24])+H2+struct.pack('<H',exit_slot*16)+H3+bytes(388+108)
    assert len(out)==1664
    out+=insn_bytes(PROLOGUE)+insn_bytes(body)+insn_bytes(epilogue(stg_ctrl))+insn_bytes([NOP]*nops)
    assert len(out)==2048,len(out)
    out+=SUF; assert len(out)==2984; return out,exit_slot
# dispatcher facts parsed from emit_sm75_cubin_v3_checked
disp=re.search(r'pub fn emit_sm75_cubin_v3_checked\(.*?\n\}\n',SRC,re.S).group(0)
modes={}
for m in re.finditer(r'let b = (put_mode(\d+)_\w+)\(out, p7\);\s*let e = put_parallel_epilogue_ctrl\(out, b, (0x[0-9a-f]+)\); put_nops\(out, e, (\d+)\)',disp):
    modes[int(m.group(2))]=(m.group(1),int(m.group(3),16),int(m.group(4)))
assert sorted(modes)==list(range(13)),sorted(modes)
# exit_slot_for_mode_v3 as written in the source
def exit_slot_src(mode):
    if mode in (0,1): return 15
    if mode in (2,5,6,8,11): return 16
    if mode in (3,4,7,9): return 17
    if mode==10: return 18
    return 21
res={}
for mode,(fn,ctrl,nops) in sorted(modes.items()):
    body=words_of(fn); raw,es=build(body,ctrl,nops); assert es==exit_slot_src(mode),(mode,es)
    open(os.path.join(OUTDIR,'own_mode%d.cubin'%mode),'wb').write(raw)
    res['mode%d'%mode]={'sha256':hashlib.sha256(raw).hexdigest(),'body_insns':len(body),'stg_ctrl':hex(ctrl),'nops':nops,'exit_slot':es}
# swiglu: facts parsed from rattle_emit_sm75_swiglu_cubin
sw=re.search(r'pub extern "C" fn rattle_emit_sm75_swiglu_cubin\(.*?\n\}\n',SRC,re.S).group(0)
slot=int(re.search(r'debug_frame_cfa_byte\((\d+)\)',sw).group(1)); slot2=int(re.search(r'exit_instr_offset\((\d+)\)',sw).group(1))
ctrl=int(re.search(r'put_parallel_epilogue_ctrl\(out, p8, (0x[0-9a-f]+)\)',sw).group(1),16); nops=int(re.search(r'put_nops\(out, p9, (\d+)\)',sw).group(1))
body=words_of('put_swiglu'); raw,es=build(body,ctrl,nops)
assert slot==slot2==es,(slot,slot2,es)
open(os.path.join(OUTDIR,'own_swiglu.cubin'),'wb').write(raw)
res['swiglu']={'sha256':hashlib.sha256(raw).hexdigest(),'body_insns':len(body),'stg_ctrl':hex(ctrl),'nops':nops,'exit_slot':es}
json.dump(res,open(os.path.join(OUTDIR,'own_emit.json'),'w'),indent=1)
for k,v in res.items(): print(k,v['sha256'],v['body_insns'],v['stg_ctrl'],v['nops'],v['exit_slot'])
