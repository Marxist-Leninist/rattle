#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Qualification only: compile independent PTX semantics with external oracle."""
import argparse, hashlib, json, pathlib, random, struct, subprocess,tempfile
from pack_cubin import build,read_words,validate_text
def ptx(mode,k):
    name=mode+'_u32'; add=mode=='add'
    src_param=', .param .u32 src' if add else ''
    xdecl='.reg .u32 %x,%v;' if add else '.reg .u32 %v;'
    op=f'ld.param.u32 %x,[src];\nadd.u32 %v,%x,{k};' if add else f'mov.u32 %v,{k};'
    return f'.version 8.4\n.target sm_75\n.address_size 64\n.visible .entry {name}(.param .u64 dest{src_param}) {{\n.reg .u64 %p;\n{xdecl}\nld.param.u64 %p,[dest];\n{op}\nst.global.u32 [%p],%v;\nret;\n}}\n'
def main():
    pa=argparse.ArgumentParser();pa.add_argument('--emitter',type=pathlib.Path,required=True);pa.add_argument('--ptxas',type=pathlib.Path,required=True);pa.add_argument('--out',type=pathlib.Path,required=True);a=pa.parse_args()
    rg=random.Random(0x53415353)
    constants=sorted(set([1,2,7,127,128,255,256,257,65535,65536,0x12345678,0x7fffffff,0x80000000,0xfffffffe,0xffffffff]+[rg.randrange(1,2**32) for _ in range(48)]))
    result=[]
    with tempfile.TemporaryDirectory() as d:
        d=pathlib.Path(d)
        for mode in ('store','add'):
            for k in constants:
                (d/'ref.ptx').write_text(ptx(mode,k))
                subprocess.run([str(a.ptxas.resolve()),'-arch=sm_75','-O3',str(d/'ref.ptx'),'-o',str(d/'ref.cubin')],check=True,timeout=10,capture_output=True)
                ref=(d/'ref.cubin').read_bytes()
                text=read_words(a.emitter,mode,k)
                actual=build(mode,text)
                assert actual==ref,(mode,k,[(i,x,y) for i,(x,y) in enumerate(zip(actual,ref)) if x!=y][:12])
                # Both instruction and control-bit mutations must disagree with independent oracle.
                for off in range(0,len(text),16):
                    for bitpos in (0,8):
                        mut=bytearray(text);mut[off+bitpos]^=1
                        assert build(mode,bytes(mut))!=ref
                        try:validate_text(mode,k,bytes(mut))
                        except ValueError:pass
                        else:raise AssertionError('mutant accepted by pack gate')
                if k in (0x12345678,0xffffffff):
                    (a.out/f'{mode}-{k}.cubin').write_bytes(actual)
                result.append({'mode':mode,'imm':k,'sha256':hashlib.sha256(actual).hexdigest(),'bytes':len(actual)})
    bad=[('store','0'),('add','0'),('add','4294967296'),('add','-1'),('add','1a'),('xor','1'),('add',''),('add','1','2')]
    for args in bad:
        p=subprocess.run([str(a.emitter.resolve()),*args],capture_output=True,timeout=10)
        assert p.returncode==2 and not p.stdout,args
    receipt={'schema':'rattle.direct.sm75.oracle.v1','full_cubin_byte_equal_cases':len(result),'total_equal_bytes':sum(v['bytes'] for v in result),'per_instruction_mutations_detected_and_rejected':len(result)*16,'invalid_cli_rejected':len(bad),'ptxas_sha256':hashlib.sha256(a.ptxas.read_bytes()).hexdigest(),'emitter_sha256':hashlib.sha256(a.emitter.read_bytes()).hexdigest(),'results':result}
    (a.out/'oracle-receipt.json').write_text(json.dumps(receipt,indent=2))
    print(json.dumps({k:v for k,v in receipt.items() if k!='results'},indent=2))
if __name__=='__main__':main()
