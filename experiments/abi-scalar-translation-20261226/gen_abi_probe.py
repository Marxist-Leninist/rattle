"""Generate independent C call / assembly ABI register-stack observer fixtures."""
import pathlib, random, struct
from oracle import rank_oracle
r=random.Random(20261226)
shapes=[tuple([0]*i+[1]*(16-i)) for i in range(17)]
shapes += [s[::-1] for s in shapes]
shapes += [tuple(r.randrange(2) for _ in range(n)) for n in (1,2,7,8,9,14,15,16) for _ in range(8)]
shapes=list(dict.fromkeys(shapes)); regs=['rdi','rsi','rdx','rcx','r8','r9']
C=['#include <stdint.h>','#include <inttypes.h>','#include <string.h>','#include <stdio.h>','uint64_t observed[16];','static double dbl(uint64_t bits){double x;memcpy(&x,&bits,8);return x;}']
A=['.text']; body=[]; nvalues=0
for i,s in enumerate(shapes):
    fn=f'probe_{i}'; C.append('extern void '+fn+'('+','.join('double' if x else 'uint64_t' for x in s)+');')
    A += [f'.globl {fn}',f'.type {fn},@function',f'{fn}:']
    want=rank_oracle(s)[0]
    vals=[]; args=[]
    for j,(x,(_,slot)) in enumerate(zip(s,want)):
        val=struct.unpack('<Q',struct.pack('<d',(i+1)*128+j+0.25))[0] if x else (0x89abcdef00000000 + i*16+j)
        vals.append(val);args.append(('dbl(' if x else '')+f'UINT64_C(0x{val:x})'+(')' if x else ''))
        kind,idx=slot
        if kind=='G': A.append(f' movq %{regs[idx]}, observed+{8*j}(%rip)')
        elif kind=='F': A.append(f' movq %xmm{idx}, observed+{8*j}(%rip)')
        else: A.extend([f' movq {idx+8}(%rsp), %rax', f' movq %rax, observed+{8*j}(%rip)'])
    A.extend([' ret',f'.size {fn}, .-{fn}'])
    body.append(f' {fn}('+','.join(args)+');')
    for j,v in enumerate(vals): body.append(f' if(observed[{j}]!=UINT64_C(0x{v:x})){{fprintf(stderr,"case {i} argument {j} mismatch\\n");return 1;}}')
    nvalues+=len(s)
C.extend(['int main(void){',*body,f' puts("{len(shapes)} native SysV caller fixtures, {nvalues} argument bit patterns passed");return 0;','}'])
A.append('.section .note.GNU-stack,"",@progbits')
root=pathlib.Path(__file__).parent; (root/'abi_probe.c').write_text('\n'.join(C)+'\n'); (root/'abi_probe.S').write_text('\n'.join(A)+'\n')
print(len(shapes),nvalues)
