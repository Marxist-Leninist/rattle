#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Construct a CUDA ELF64 cubin for a fixed scalar ABI from Rattle SASS words.

No CUDA assembler, no imported oracle binary, no input ELF template. CUDA-specific
metadata below is experimentally matched to a pinned ptxas oracle. Not a general
CUDA ELF/relocation implementation; only two fixed ABI shapes are accepted.
"""
import argparse, struct, subprocess, pathlib
P=lambda fmt,*args:struct.pack('<'+fmt,*args)
def strtab(names):
    data=bytearray(b'\0'); offsets={}
    for n in names:
        offsets[n]=len(data);data.extend(n.encode('ascii')+b'\0')
    return bytes(data),offsets
def info(attr,*args): 
    payload=b''.join(P('I',x) for x in args)
    return P('BBH',4,attr,len(payload))+payload
def imm_info(attr,v):
    return P('BBH',3,attr,v)
def param(ordinal,offset,flags):
    return P('BBH I H H I',4,0x17,12,0,ordinal,offset,flags)
def validate_text(mode,imm,text):
    """Fail closed for unsupported instruction/control/ABI patterns."""
    if mode not in ('store','add') or not 1<=imm<=0xffffffff or len(text)!=128:
        raise ValueError('invalid scalar native form')
    # Independent explicit word-mask interpretation of this narrow ISA subset.
    # Low-word immediate occupies exactly bits 32..63; no variable controls.
    common=[(0x00000000ff007986,0x000fe2000c10e904),
            (0x794d,0x000fea0003800000),
            (0xfffffff000007947,0x000fc0000383ffff),
            (0x7918,0x000fc00000000000)]
    if mode=='store':
        want=[(0x00000a0000017a02,0x000fe40000000f00),
              (0x7802,0x000fe20000000f00),
              (0x0000580000047ab9,0x000fce0000000a00)]+common+[common[-1]]
        dynamic=1
    else:
        want=[(0x00000a00ff017624,0x000fe400078e00ff),
              (0x00005a0000007a02,0x000fe20000000f00),
              (0x0000580000047ab9,0x000fc60000000a00),
              (0x7810,0x000fd00007ffe0ff)]+common
        dynamic=3
    for i,(lo,hi) in enumerate(struct.iter_unpack('<QQ',text)):
        wl,wh=want[i]
        if i==dynamic:
            if lo>>32!=imm:raise ValueError('immediate mismatch')
            lo&=0xffffffff
        if (lo,hi)!=(wl,wh):raise ValueError(f'invalid native instruction/control {i}')
    # Required EXIT directly before the intentional unreachable self BRA.
    branch=5 if mode=='store' else 6
    low,high=struct.unpack_from('<QQ',text,branch*16)
    if ((low>>32)-2**32)+((branch+1)*16)!=branch*16:
        raise ValueError('invalid padding branch target')
def read_words(emitter,mode,imm):
    if mode not in ('store','add') or not 1<=imm<=0xffffffff:raise ValueError('unsupported form')
    p=subprocess.run([str(emitter.resolve()),mode,str(imm)],capture_output=True,text=True,check=True,timeout=10)
    rows=[tuple(map(int,s.split())) for s in p.stdout.splitlines()]
    if len(rows)!=8 or any(len(r)!=3 or r[0]!=i*16 or not all(0<=v<2**64 for v in r[1:]) for i,r in enumerate(rows)):
        raise ValueError('invalid SASS word stream')
    text=b''.join(P('QQ',lo,hi) for _,lo,hi in rows)
    validate_text(mode,imm,text)
    return text
def build(mode,text):
    if mode not in ('store','add') or len(text)!=128: raise ValueError('fixed ABI')
    add=mode=='add'; name=mode+'_u32'
    tex='.text.'+name; ni='.nv.info.'+name; const='.nv.constant0.'+name; relconst='.rel.nv.constant0.'+name
    pref=['.shstrtab','.strtab','.symtab','.symtab_shndx','.nv.info',tex,ni,'.nv.shared.'+name]
    tail=['.debug_frame','.rel.debug_frame','.rela.debug_frame','.nv.callgraph','.nv.prototype','.nv.rel.action']
    shstr,sho=strtab(pref+[const,relconst]+tail)
    strs,so=strtab(pref+[relconst,const]+tail+[name])
    sections=[]
    data=bytearray(64)
    def section(n,ty,flags,contents,align=1,link=0,inf=0,entsz=0):
        data.extend(b'\0'*((-len(data))%align));off=len(data);data.extend(contents)
        sections.append((sho[n],ty,flags,0,off,len(contents),link,inf,align,entsz));return off
    def sym(n,sec,info_,other=0,size=0):
        return P('IBBHQQ',so[n],info_,other,sec,0,size)
    symbols=b'\0'*24+b''.join(sym(n,i,3) for n,i in [(tex,11),(const,10),('.debug_frame',4),('.nv.callgraph',7),('.nv.rel.action',8)])+sym(name,11,0x12,0x10,128)
    # Fixed CFI record for the scalar entry-point ABI. No machine code.
    debug=bytes.fromhex('ffffffff2400000000000000ffffffffffffffff0300047cffffffff0f0c818080280008ff8180280881808028000000ffffffff3400000000000000000000000000000000000000000000008000000000000000040400000004')+P('I',20 if add else 16)+bytes.fromhex('0c818080280004fcffff3f00000000000000')
    assert len(debug)==112
    nvglobal=info(0x2f,6,4)+info(0x12,6,0)+info(0x11,6,0)+info(0x12,6,0)
    kbytes=12 if add else 8
    nvkernel=info(0x36,1)+info(0x37,124)+P('BBHIHH',4,0x0a,8,2,0x160,kbytes)+imm_info(0x19,kbytes)
    if add:nvkernel+=param(1,8,0x11f000)
    nvkernel+=param(0,0,0x21f000)+imm_info(0x1b,255)+info(0x1c,80 if add else 64)
    callgraph=b''.join(P('II',0,v) for v in (0xffffffff,0xfffffffe,0xfffffffd,0xfffffffc))
    # Fixed experimentally qualified relocation action record.
    reloc_action=P('Q',0x73)+P('Q',0x3605002511000000)
    relocation=P('QQ',0x44,(6<<32)|2)
    section('.shstrtab',3,0,shstr)
    section('.strtab',3,0,strs)
    section('.symtab',2,0,symbols,8,2,6,24)
    section('.debug_frame',1,0,debug)
    section('.nv.info',0x70000000,0,nvglobal,4,3)
    section(ni,0x70000000,0x40,nvkernel,4,3,11)
    section('.nv.callgraph',0x70000001,0,callgraph,4,3,0,8)
    section('.nv.rel.action',0x7000000b,0,reloc_action,8,0,0,8)
    section('.rel.debug_frame',9,0x40,relocation,8,3,4,16)
    cstart=section(const,1,0x42,b'\0'*(0x160+kbytes),4,0,11)
    text_start=section(tex,1,6,text,128,3,(4<<24)|6)
    end=len(data);shoff=end
    data.extend(bytes(64))
    for sec in sections:data.extend(P('IIQQQQIIQQ',*sec))
    phoff=len(data)
    for ty,off,size in [(6,phoff,168),(1,cstart,end-cstart),(1,phoff,168)]:
        data.extend(P('IIQQQQQQ',ty,5,off,0,0,size,size,8))
    ident=b'\x7fELF\x02\x01\x013\x07'+bytes(7)
    data[:64]=P('16sHHIQQQIHHHHHH',ident,2,190,124,0,phoff,shoff,0x4b054b,64,56,3,64,12,1)
    assert text_start%128==0 and len(sections)==11 and len(data)==phoff+168
    return bytes(data)
def main():
    a=argparse.ArgumentParser()
    a.add_argument('--emitter',type=pathlib.Path,required=True)
    a.add_argument('mode',choices=('store','add'));a.add_argument('imm',type=int)
    a.add_argument('output',type=pathlib.Path);o=a.parse_args()
    o.output.write_bytes(build(o.mode,read_words(o.emitter,o.mode,o.imm)))
if __name__=='__main__':main()
