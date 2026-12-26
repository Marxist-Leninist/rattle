#!/usr/bin/env python3
"""Independent byte check against the AnTT body, preserving the emitter-proof boundary."""
import hashlib,json,re,struct
from pathlib import Path
B=Path(__file__).resolve().parent
raw=(B/'out/swiglu_sm75.cubin').read_bytes()
old=(B/'out/mode0.cubin').read_bytes()
spec=(B/'SwiGLUSm75.antt').read_text().split('body_swiglu =',1)[1].split('abbrev pub swiglu_fp32',1)[0]
pattern=r'sm75_(imm|const)_word (\d+) (\d+) (\d+) (\d+), sm75_top_word (\d+) (\d+)'
words=[]
for kind,*args in re.findall(pattern,spec):
    op,rd,rs,arg,ctrl,body=map(int,args)
    lo=op+(rd<<16)+(rs<<24)+((arg<<32) if kind=='imm' else ((arg//4)<<40))
    words.append((lo,(ctrl<<40)+body))
assert len(words)==12
assert len(raw)==len(old)==2984
for i,pair in enumerate(words):assert struct.unpack_from('<QQ',raw,1760+16*i)==pair,('body',i)
assert raw[1664:1760]==old[1664:1760],'bounds prologue'
assert struct.unpack_from('<QQ',raw,1952)==(0x7386+(6<<24)+(9<<32),(0x3ffef<<40)+0x10e900),'store'
assert raw[1968:2000]==old[1904:1936],'EXIT and BRA'
assert raw[2000:2048]==old[1936:1984],'NOPs'
assert raw[2048:]==old[2048:],'ELF suffix'
assert raw[909]==52 and struct.unpack_from('<H',raw,1096)[0]==304,'exit metadata'
for i in range(1664):
    if i not in [909,1096,1097]:assert raw[i]==old[i],('unchanged container byte',i)
r={'byte_validation_passed':True,'body_words_checked':len(words),'baseline_prologue_suffix_preserved':True,
   'sha256':hashlib.sha256(raw).hexdigest(),'scope':'Executable bytes checked independently against AnTT word list, not a strengthened byte-array postcondition in Rattle.'}
(B/'out/encoding_receipt.json').write_text(json.dumps(r,indent=2))
print(json.dumps(r,indent=2))
