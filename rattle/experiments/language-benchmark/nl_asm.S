.intel_syntax noprefix
.text
.globl asm_scan
.type asm_scan,@function
asm_scan:
 xor eax,eax
 mov edx,10
 vmovd xmm0,edx
 vpbroadcastb ymm0,xmm0
 cmp rsi,32
 jb .Ltail
.Lblock:
 vpcmpeqb ymm1,ymm0,[rdi]
 vpmovmskb edx,ymm1
 popcnt edx,edx
 add rax,rdx
 add rdi,32
 sub rsi,32
 cmp rsi,32
 jae .Lblock
.Ltail:
 test rsi,rsi
 jz .Lend
.Lloop:
 xor edx,edx
 cmp byte ptr [rdi],10
 sete dl
 add rax,rdx
 inc rdi
 dec rsi
 jne .Lloop
.Lend:
 vzeroupper
 ret
.size asm_scan,.-asm_scan
.section .note.GNU-stack,"",@progbits
