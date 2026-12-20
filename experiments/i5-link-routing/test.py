from pathlib import Path
import hashlib
import random
import re
import subprocess
import sys

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def dump(binary,symbol):
    return subprocess.check_output(['objdump','-d','--disassemble='+symbol,binary],text=True)

for program in ('stock','legacy'):
    print(program,sha(program),Path(program).stat().st_size)
    checks=(('fixture::main','rattle_compare'),('fixture::main','rattle_fill'),
            ('fixture::main','core::ptr::copy_nonoverlapping'),
            ('core::ptr::copy_nonoverlapping','rattle_copy'),
            ('core::ptr::bytes::write_bytes','rattle_fill'))
    for caller,target in checks:
        assert re.search(r'call[^\n]*<'+re.escape(target)+r'>',dump(program,caller)), (caller,target)
        print('edge',caller,'->',target)
    for symbol,inst in [('rattle_fill','vpbroadcastq'),('rattle_compare','vpcmpeqq')]:
        ins=[l for l in dump(program,symbol).splitlines() if inst in l and '%ymm' in l]
        if program=='stock' or '--require-routed' not in sys.argv:
            assert ins
        if ins: print('AVX2',symbol,ins[0].strip())
    r=random.Random(734093)
    lengths=(0,1,2,3,4,7,8,15,16,17,31,32,33,63,64,65,127,128,129,255,256,257,511,512,513,1023,1024,1025)
    n=0
    for length in lengths:
        for data in (bytes(length),bytes([255])*length,r.randbytes(length)):
            p=subprocess.run(['./'+program],input=data,capture_output=True,check=True)
            assert p.stdout==data and not p.stderr
            n+=1
    print('PASS exact input echo cases',n)
print('SAME ELF:',sha('stock')==sha('legacy'))

if '--require-routed' in sys.argv:
    for helper in ('rattle_copy','rattle_fill','rattle_compare'):
        a,b=(dump(p,helper).split('Disassembly of section .text:',1)[1] for p in ('stock','legacy'))
        # The replacement should specifically remove vector prefixes in these scalar functions.
        assert a!=b and re.search(r'%ymm|%zmm|\bvzeroupper\b',a), helper
        assert not re.search(r'%ymm|%zmm|\bvzeroupper\b',b), helper
    assert sha('stock')!=sha('legacy')
