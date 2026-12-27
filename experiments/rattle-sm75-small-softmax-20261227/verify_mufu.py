# SPDX-License-Identifier: Apache-2.0
"""Independent restricted MUFU field checks with a disassembler oracle."""
import re, json, argparse, subprocess
from pathlib import Path
import z3
from driver import ROOT, V1_NAMES
from softmax_elf import require, PROFILES, checked_image
from small_elf import ABI, checked_small_image, profile


def unpack(word):
    # Register-to-register forms only. Ignore bits 105..127 (scheduling).
    if word & 0xfff != 0x308:
        return None
    hi=word>>64 & ((1<<41)-1)
    require(hi in (0x800,0x1000) and not (word & 0xffffff00ff000000),'unsupported MUFU form')
    return ('EX2' if hi==0x800 else 'RCP',(word>>12)&15,(word>>16)&255,(word>>32)&255)


def reference(path,binary):
    raw=subprocess.check_output([binary,'-c',str(path)],text=True)
    pat=r'/\*([0-9a-fA-F]+)\*/\s*(?:@(!?)P(\d+)\s+)?MUFU\.(EX2|RCP)\s+R(\d+),\s*R(\d+)\s*;'
    out={int(slot,16)//16:(op,int(pred)+(8 if neg else 0) if pred else 7,int(dst),int(src))
        for slot,neg,pred,op,dst,src in re.findall(pat,raw)}
    require(len(out)==raw.count('MUFU.'),'unparsed instruction')
    return out


def prove():
    # Check packing and extraction of operand fields for every modelled operand.
    pred,dst,src,tag,ctrl=[z3.BitVec(k,w) for k,w in [
        ('p',4),('d',8),('s',8),('function',1),('ctrl',23)]]
    def pack(x,lo):
        return z3.ZeroExt(128-x.size(),x)<<lo
    bits=0x308|pack(pred,12)|pack(dst,16)|pack(src,32)|pack(ctrl,105)|z3.If(
        tag==0,z3.BitVecVal(0x800<<64,128),z3.BitVecVal(0x1000<<64,128))
    s=z3.SolverFor('QF_BV')
    s.add(z3.Or(z3.Extract(11,0,bits)!=0x308,z3.Extract(15,12,bits)!=pred,
                z3.Extract(23,16,bits)!=dst,z3.Extract(39,32,bits)!=src,
                z3.Extract(104,64,bits)!=z3.If(tag==0,z3.BitVecVal(0x800,41),z3.BitVecVal(0x1000,41)),
                z3.Extract(127,105,bits)!=ctrl))
    require(s.check()==z3.unsat,'packing')
    s=z3.SolverFor('QF_BV')
    s.add(z3.Extract(40,33,bits)!=src)
    require(s.check()==z3.sat,'misaligned source negative control')
    return {'field_round_trip':'unsat','shifted_source':'sat'}


def run(old,new,binary):
    report={'model':prove(),'images':{}}
    for key in [*V1_NAMES,*ABI]:
        legacy=key in V1_NAMES
        path=old/(V1_NAMES[key]+'.cubin') if legacy else new/(key+'.cubin')
        buf=(checked_image if legacy else checked_small_image)(key,path.read_bytes())
        p=PROFILES[key] if legacy else profile(key)[0]
        words=[int.from_bytes(buf[x:x+16],'little') for x in range(p.offset,p.offset+p.length,16)]
        got={i:unpack(x) for i,x in enumerate(words) if unpack(x)}
        actual=reference(path,binary)
        require(actual==got,'disassembler operand mismatch')
        fails=0
        for i in got:
            for bit in range(105):
                try:
                    if unpack(words[i]^(1<<bit))==actual[i]:
                        raise RuntimeError('undetected operand mutation')
                except ValueError:
                    pass
                fails+=1
        report['images'][key]=dict(fields=got,mutations_detected=fails)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('legacy',type=Path)
    parser.add_argument('--emitted',type=Path,default=ROOT/'out')
    parser.add_argument('--nvdisasm',default='nvdisasm')
    args=parser.parse_args()
    print(json.dumps(run(args.legacy,args.emitted,args.nvdisasm),indent=2))
