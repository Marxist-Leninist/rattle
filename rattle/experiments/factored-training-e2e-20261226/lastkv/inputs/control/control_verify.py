"""Independent scoped sm75 scheduling audit of static candidate bytes.
Control fields from CuAssembler MIT rev96a9f72baf00f40b9b299653fcef8d3e2b4a3d49,
CuAsm/CuSMVersion.py CCPos_7x_8x=105 and CuControlCode.py splitCode.
Four-cycle FADD/FMUL dependency model from Jia et al., arXiv:1903.07486
microbenchmarks; NVIDIA tuning guide confirms core FMA4 cycles. This is not
a complete scheduler or hardware proof. No GPU used.
"""
import pathlib,struct,json,hashlib,re
P=pathlib.Path(__file__).parent
def instr(blob,i):return struct.unpack_from('<QQ',blob,1664+16*i)
def ctrl(hi):
    c=(hi>>41)&0x1ffff
    return dict(wait=(c>>11)&63,read=(c>>8)&7,write=(c>>5)&7,yield_bit=(c>>4)&1,stall=c&15)
def checks(blob,original):
    if len(blob)!=2984:return False
    # Original same qualified launch shape, pointer prologue, loads and epilogue.
    if any(instr(blob,i)!=instr(original,i) for i in range(12)):return False
    cs={i:ctrl(instr(blob,i)[1]) for i in range(9,16)}
    a,b=cs[9]['write'],cs[10]['write']
    if a==b or a>=6 or b>=6:return False
    if not (cs[12]['wait']&(1<<a)) or not(cs[13]['wait']&(1<<b)):return False
    if min(cs[i]['stall'] for i in (12,13,14))<4:return False
    if any(cs[i]['read']!=7 or cs[i]['write']!=7 for i in (12,13,14)):return False
    # Arithmetic opcodes and destination/source ownership verified separately by
    # vendor disassembly; reject opcode, operand and FTZ/high body variants.
    for i,lo,body in ((12,0x00005e0002097a20,0x0000400000),(13,0x00005f0004047a20,0x0000400000),(14,0x0000000409097221,0)):
        p,q=instr(blob,i)
        if p!=lo or q&((1<<40)-1)!=body:return False
    if instr(blob,15)!=(0x0000000906007386,0x000fe2000010e900):return False
    return True

def main():
    blob=(P/'static-candidate.cubin').read_bytes();original=(P/'base0.cubin').read_bytes()
    assert hashlib.sha256(blob).hexdigest()=='da777ff982bf9093fd645d304b85fe163871743d2e0c435a4172500e967ce8e7'
    assert checks(blob,original)
    dis=(P/'static-candidate.nvdisasm').read_text()
    expected={0x50:'@P0 EXIT',0x90:'LDG.E.SYS R2, [R2]',0xa0:'LDG.E.SYS R4, [R4]',0xc0:'FMUL R9, R2, c[0x0][0x178]',0xd0:'FMUL R4, R4, c[0x0][0x17c]',0xe0:'FADD R9, R9, R4',0xf0:'STG.E.SYS [R6], R9',0x100:'EXIT'}
    actual={int(off,16):s.strip() for off,s in re.findall(r'/\*([0-9a-f]{4})\*/\s+(.*?)\s*;',dis)}
    assert all(actual[k]==v for k,v in expected.items()),actual
    assert not any('FFMA' in x or '.FTZ' in x for x in actual.values())
    mutants={}
    for name,i,mask in [('drop_ldg_R2_wait',12,1<<(41+11+2)),('drop_ldg_R4_wait',13,1<<(41+11+3)),('short_first_mul_stall',12,7<<41),('short_second_mul_stall',13,7<<41),('short_fadd_stall',14,7<<41)]:
        b=bytearray(blob);lo,hi=instr(b,i);struct.pack_into('<QQ',b,1664+16*i,lo,hi^mask)
        assert not checks(b,original);mutants[name]='rejected'
    print(json.dumps(dict(candidate_sha256=hashlib.sha256(blob).hexdigest(),disassembly_sha256=hashlib.sha256(dis.encode()).hexdigest(),vendor_disassembler_version='12.6.77',arithmetic_decode={hex(k):v for k,v in expected.items()},controls={str(i):ctrl(instr(blob,i)[1]) for i in range(9,16)},named_controls=mutants,scope='static control field and dependency audit under 4-cycle FP32 model; no Rattle generated output or actual GPU'),indent=2))
if __name__=='__main__':main()
