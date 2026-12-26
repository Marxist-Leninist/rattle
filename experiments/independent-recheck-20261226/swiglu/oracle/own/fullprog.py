import re,struct
A=open('pub/gpu/SassFullIsaV2.antt',encoding='utf-8').read(); S=open('pub/gpu/SwiGLUSm75.antt',encoding='utf-8').read()
def words(txt,env={}):
    out=[]
    for kind,a,b,c,d,e,f in re.findall(r'sm75_(imm|const)_word (\d+) (\d+) (\d+) (\d+),\s+sm75_top_word (\w+) (\d+)',txt):
        op,rd,rs,arg,body=int(a),int(b),int(c),int(d),int(f); ctrl=env[e] if e in env else int(e)
        out.append((op+(rd<<16)+(rs<<24)+((arg<<32) if kind=='imm' else ((arg//4)<<40)),(ctrl<<40)+body))
    return out
pro=words(A.split('prog_prologue =',1)[1].split('abbrev pub prog_epilogue_ctrl',1)[0])
epi=words(A.split('prog_epilogue_ctrl stg_ctrl =',1)[1].split('abbrev pub append_insns',1)[0],{'stg_ctrl':262127})
body=words(S.split('body_swiglu =',1)[1].split('abbrev pub swiglu_fp32',1)[0])
full=pro+body+epi
raw=open('own/own_swiglu.cubin','rb').read()
emitted=[struct.unpack_from('<QQ',raw,1664+16*i) for i in range(24)]
print('AnTT full_prog_ctrl 262127 body_swiglu: %d+%d+%d = %d words'%(len(pro),len(body),len(epi),len(full)))
print('cubin text words [0:21] == AnTT full program:',emitted[:21]==full)
print('theorem ctrl literal 262127 == emitted STG ctrl:',(emitted[18][1]>>40)==262127,hex(emitted[18][1]>>40))
nop=(0x7918,0x000fc0<<40); print('remaining 3 words are NOP:',emitted[21:]==[nop]*3)
import hashlib; print('cubin sha256',hashlib.sha256(raw).hexdigest())
