#!/usr/bin/env python3
# Own decoder for the 128-bit sm_75 words (fields as documented in SassFullIsaV2.antt) + checks.
import re,struct,sys,json,collections
def dec(lo,hi):
    d=dict(op=lo&0xffff, rd=(lo>>16)&0xff, rs1=(lo>>24)&0xff, rs2=(lo>>32)&0xff, imm=lo>>32, cb=((lo>>40))*4,
           body=hi&((1<<40)-1), ctrl=hi>>40)
    d['rs3']=d['body']&0xff; d['neg1']=(d['body']>>8)&1; d['neg2']=lo>>63; d['sr']=(d['body']>>8)&0xff
    d['mufu']=(d['body']>>10)&7; d['ftz']=(d['body']>>16)&1
    c=d['ctrl']; d['stall']=(c>>1)&0xf; d['yield']=(c>>5)&1; d['wr']=(c>>6)&7; d['rdb']=(c>>9)&7; d['wait']=(c>>12)&0x3f; d['ctl_hi']=c>>18; d['ctl_b0']=c&1
    return d
R=lambda r:'RZ' if r==255 else 'R%d'%r
C=lambda cb:'c[0x0][0x%x]'%cb
MUFU={2:'EX2',3:'LG2',4:'RCP',5:'RSQ'}
SR={0x25:'SR_CTAID.X',0x21:'SR_TID.X'}
def render(d):
    op=d['op']; ftz='.FTZ' if d['ftz'] else ''
    if op==0x7918: return 'NOP'
    if op==0x794d: return 'EXIT'
    if op==0x094d: return '@P0 EXIT'
    if op==0x7919: return 'S2R %s, %s'%(R(d['rd']),SR.get(d['sr'],'SR_?%x'%d['sr']))
    if op==0x7802: return 'MOV %s, 0x%x'%(R(d['rd']),d['imm'])
    if op==0x7a02: return 'MOV %s, %s'%(R(d['rd']),C(d['cb']))
    if op==0x7a24: return 'IMAD %s, %s, %s, %s'%(R(d['rd']),R(d['rs1']),C(d['cb']),R(d['rs3']))
    if op==0x7810: return 'IADD3 %s, %s, 0x%x, RZ'%(R(d['rd']),R(d['rs1']),d['imm'])
    if op==0x7a0c: return 'ISETP.GE.U32.AND P0, PT, %s, %s, PT'%(R(d['rs1']),C(d['cb']))
    if op==0x8947: return '@!P0 BRA 0x%x'%d['imm']
    if op==0x7947: return 'BRA 0x%x'%d['imm']
    if op==0x7625: return 'IMAD.WIDE.U32 %s, %s, %s, %s'%(R(d['rd']),R(d['rs1']),R(d['rs3']),C(d['cb']))
    if op==0x7381: return 'LDG.E.SYS %s, [%s]'%(R(d['rd']),R(d['rs1']))
    if op==0x7386: return 'STG.E.SYS [%s], %s'%(R(d['rs1']),R(d['rs2']))
    if op==0x7220: return 'FMUL%s %s, %s, %s'%(ftz,R(d['rd']),R(d['rs1']),R(d['rs2']))
    if op==0x7a20: return 'FMUL%s %s, %s, %s'%(ftz,R(d['rd']),R(d['rs1']),C(d['cb']))
    if op==0x7221: return 'FADD%s %s, %s%s, %s%s'%(ftz,R(d['rd']),'-' if d['neg1'] else '',R(d['rs1']),'-' if d['neg2'] else '',R(d['rs2']))
    if op==0x7621: return 'FADD%s %s, %s%s, %s'%(ftz,R(d['rd']),'-' if d['neg1'] else '',R(d['rs1']),C(d['cb']))
    if op==0x7223: return 'FFMA%s %s, %s, %s, %s'%(ftz,R(d['rd']),R(d['rs1']),R(d['rs2']),R(d['rs3']))
    if op==0x7a23: return 'FFMA%s %s, %s, %s, %s'%(ftz,R(d['rd']),R(d['rs1']),C(d['cb']),R(d['rs3']))
    if op==0x7623: return 'FFMA%s %s, %s, %s, %s'%(ftz,R(d['rd']),R(d['rs1']),R(d['rs3']),C(d['cb']))
    if op in(0x7209,0x7a09,0x7809): return 'FMNMX ...'
    if op==0x7308: return 'MUFU.%s %s, %s'%(MUFU.get(d['mufu'],'?%d'%d['mufu']),R(d['rd']),R(d['rs2']))
    return 'UNKNOWN_0x%04x'%op
def ctl(d):
    w=''.join(str(i) if d['wait']>>i&1 else '-' for i in range(6))
    return 'B%s:R%s:W%s:%s:S%02d'%(w,'-' if d['rdb']==7 else d['rdb'],'-' if d['wr']==7 else d['wr'],'Y' if d['yield'] else '-',d['stall'])
def text_words(raw): return [struct.unpack_from('<QQ',raw,1664+16*i) for i in range(24)]
norm=lambda s:re.sub(r'\s+',' ',s.strip())
if __name__=='__main__':
    own=open('own/own_swiglu.cubin','rb').read()
    ws=text_words(own)
    # 1. AnTT word list (decimal) vs .rt (hex) vs emitted bytes
    spec=open('pub/gpu/SwiGLUSm75.antt',encoding='utf-8').read().split('body_swiglu =',1)[1].split('abbrev pub swiglu_fp32',1)[0]
    antt=[]
    for kind,a,b,c,e,f,g in re.findall(r'sm75_(imm|const)_word (\d+) (\d+) (\d+) (\d+), sm75_top_word (\d+) (\d+)',spec):
        op,rd,rs,arg,ctrl,body=map(int,(a,b,c,e,f,g))
        antt.append((op+(rd<<16)+(rs<<24)+((arg<<32) if kind=='imm' else ((arg//4)<<40)),(ctrl<<40)+body))
    print('AnTT body words',len(antt),'== emitted body words [6:18]:',antt==ws[6:18])
    # 2. decode and compare with published nvdisasm listing
    dis=open('pub/gpu/out/swiglu.nvdisasm.txt').read()
    lines=re.findall(r'/\*([0-9a-f]{4})\*/\s+(.*?)\s*;',dis)
    print('nvdisasm instruction lines',len(lines))
    allok=True; rows=[]
    for i,(lo,hi) in enumerate(ws):
        d=dec(lo,hi); mine=render(d)
        off,theirs=lines[i] if i<len(lines) else ('----','<none>')
        t=norm(theirs); m=norm(mine)
        if t.startswith('BRA'): okk=m.startswith('BRA') and d['imm']==0xfffffff0   # rel -16 = branch to self; nvdisasm prints label
        else: okk=(t==m)
        okk=okk and int(off,16)==16*i; allok&=okk
        rows.append((i,lo,hi,mine,ctl(d),okk))
        print('%2d %04x lo=%016x hi=%016x  %-44s %-22s ctrl=0x%06x body=0x%010x %s'%(i,16*i,lo,hi,mine,ctl(d),d['ctrl'],d['body'],'OK' if okk else 'MISMATCH vs nvdisasm: '+t))
    print('ALL 24 decoded instructions match published nvdisasm tokens:',allok)
    # 3. context analysis vs base modes (from own-emitted base cubins)
    base=collections.defaultdict(set); base_ctrl=set(); base_opbody=collections.defaultdict(set); base_mufu=set()
    for m in range(13):
        raw=open('own/own_mode%d.cubin'%m,'rb').read()
        for lo,hi in text_words(raw):
            d=dec(lo,hi); base[d['op']].add(d['ctrl']); base_ctrl.add(d['ctrl']); base_opbody[d['op']].add(d['body']&~0xff if d['op'] not in (0x7308,) else d['body'])
            if d['op']==0x7308: base_mufu.add(d['mufu'])
    print('base opcode words in emitted text:',len(base),sorted('0x%04x'%o for o in base))
    for i,(lo,hi) in enumerate(ws):
        d=dec(lo,hi); flags=[]
        if d['op'] not in base: flags.append('NEW OPCODE WORD')
        if d['ctrl'] not in base_ctrl: flags.append('NEW CONTROL WORD (never in base)')
        elif d['ctrl'] not in base[d['op']]: flags.append('control word never used WITH THIS OPCODE in base (base uses it on: %s)'%','.join(sorted('0x%04x'%o for o in base if d['ctrl'] in base[o])))
        bb=d['body']&~0xff if d['op']!=0x7308 else d['body']
        if bb not in base_opbody[d['op']] and d['op'] in base: flags.append('body/flag bits 0x%x new for this opcode'%bb)
        if d['op']==0x7308 and d['mufu'] not in base_mufu: flags.append('NEW MUFU FUNCTION')
        if flags: print('FLAG insn %2d %-40s ctrl=0x%06x %s :: %s'%(i,render(d),d['ctrl'],ctl(d),' ; '.join(flags)))
    # 4. simple scoreboard dependency check (public CuAssembler-style field layout; NOT in the proved model)
    pend={}  # reg -> barrier index pending
    issues=[]
    def reads(d):
        op=d['op']
        if op in(0x7a24,): return [d['rs1'],d['rs3']]
        if op==0x7625: return [d['rs1'],d['rs3']]
        if op==0x7381: return [d['rs1']]
        if op==0x7386: return [d['rs1'],d['rs2']]
        if op in(0x7220,0x7221): return [d['rs1'],d['rs2']]
        if op in(0x7a20,0x7621,0x7a0c,0x7810): return [d['rs1']]
        if op==0x7308: return [d['rs2']]
        return []
    for i,(lo,hi) in enumerate(ws[:20]):
        d=dec(lo,hi)
        for b in range(6):
            if d['wait']>>b&1:
                for r in [r for r,bb in pend.items() if bb==b]: del pend[r]
        for r in reads(d):
            if r in pend: issues.append('insn %d %s reads %s still pending on barrier %d'%(i,render(d),R(r),pend[r]))
        if d['wr']!=7 and d['op'] in(0x7381,0x7308,0x7919): pend[d['rd']]=d['wr']
    print('scoreboard dependency issues:',issues if issues else 'none (every LDG/MUFU/S2R result is awaited before use)')
