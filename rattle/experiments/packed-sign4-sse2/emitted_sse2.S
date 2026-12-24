
.intel_syntax noprefix
.text
.globl rattle_bink_sign4_sse2
.type rattle_bink_sign4_sse2,@function
.macro EXPAND_INPUT
 movdqu xmm0, XMMWORD PTR [rdi]
 pxor xmm0,xmm14
 movdqa xmm1,xmm0
 punpcklbw xmm1,xmm15
 punpckhbw xmm0,xmm15
 movdqa xmm3,xmm1
 punpcklwd xmm3,xmm15
 punpckhwd xmm1,xmm15
 movdqa xmm5,xmm0
 punpcklwd xmm5,xmm15
 punpckhwd xmm0,xmm15
.endm
.macro GROUP_F32 x,off
 movdqa xmm7,\x
 movdqa xmm8,\x
 pand xmm7,xmm13
 pand xmm8,xmm12
 pslld xmm7,28
 pslld xmm8,24
 por xmm7,xmm11
 por xmm8,xmm11
 movdqa xmm9,xmm7
 punpckldq xmm7,xmm8
 punpckhdq xmm9,xmm8
 movdqu XMMWORD PTR [rdx+\off],xmm7
 movdqu XMMWORD PTR [rdx+\off+16],xmm9
.endm
.macro GROUP_16 x,off
 movdqa xmm7,\x
 movdqa xmm8,\x
 pand xmm7,xmm13
 pand xmm8,xmm12
 pslld xmm7,12
 pslld xmm8,24
 por xmm7,xmm8
 por xmm7,xmm11
 movdqu XMMWORD PTR [rdx+\off],xmm7
.endm
rattle_bink_sign4_sse2:
 xor eax,eax
 cmp r8,2
 ja .fail
 test rsi,rsi
 jz .fail
 cmp rsi,134217728
 ja .fail
 test rdi,rdi
 jz .fail
 test rdx,rdx
 jz .fail
 movabs r9,281474976710656
 cmp rdi,r9
 ja .fail
 cmp rdx,r9
 ja .fail
 mov r10,4
 test r8,r8
 jnz .stride
 mov r10,8
.stride:
 mov r11,rsi
 imul r11,r10
 cmp r11,rcx
 jne .fail
 lea r9,[r10-1]
 test rdx,r9
 jnz .fail
 lea r9,[rdi+rsi]
 cmp r9,rdx
 jbe .disjoint
 lea r9,[rdx+rcx]
 cmp r9,rdi
 ja .fail
.disjoint:
 # CPUID before any SSE2 instruction. Exact scalar fallback.
 mov r9,rdx
 push rbx
 mov eax,1
 cpuid
 test edx,0x04000000
 pop rbx
 mov rdx,r9
 mov rax,rsi
 jz .scalar_dispatch
 cmp rsi,16
 jb .scalar_dispatch
 pxor xmm15,xmm15
 movdqa xmm14,XMMWORD PTR [rip+.neg]
 movdqa xmm13,XMMWORD PTR [rip+.lo]
 movdqa xmm12,XMMWORD PTR [rip+.hi]
 test r8,r8
 jnz .setup_16
 movdqa xmm11,XMMWORD PTR [rip+.f32]
.vector_f32:
 cmp rsi,16
 jb .scalar_f32
 EXPAND_INPUT
 GROUP_F32 xmm3,0
 GROUP_F32 xmm1,32
 GROUP_F32 xmm5,64
 GROUP_F32 xmm0,96
 add rdi,16
 add rdx,128
 sub rsi,16
 jmp .vector_f32
.setup_16:
 cmp r8,1
 jne .setup_f16
 movdqa xmm11,XMMWORD PTR [rip+.bf16]
 jmp .vector_16
.setup_f16:
 movdqa xmm11,XMMWORD PTR [rip+.f16]
.vector_16:
 cmp rsi,16
 jb .scalar_16
 EXPAND_INPUT
 GROUP_16 xmm3,0
 GROUP_16 xmm1,16
 GROUP_16 xmm5,32
 GROUP_16 xmm0,48
 add rdi,16
 add rdx,64
 sub rsi,16
 jmp .vector_16
.scalar_dispatch:
 test r8,r8
 jnz .scalar_16
.scalar_f32:
 movabs r11,0x3f8000003f800000
.loop_f32:
 test rsi,rsi
 jz .done
 movzx r9d,BYTE PTR [rdi]
 xor r9d,136
 mov r10,r9
 and r9,8
 and r10,128
 shl r9,28
 shl r10,56
 or r9,r10
 or r9,r11
 mov QWORD PTR [rdx],r9
 inc rdi
 add rdx,8
 dec rsi
 jmp .loop_f32
.scalar_16:
 mov r11d,0x3c003c00
 cmp r8,1
 jne .loop_16
 mov r11d,0x3f803f80
.loop_16:
 test rsi,rsi
 jz .done
 movzx r9d,BYTE PTR [rdi]
 xor r9d,136
 mov r10d,r9d
 and r9d,8
 and r10d,128
 shl r9d,12
 shl r10d,24
 or r9d,r10d
 or r9d,r11d
 mov DWORD PTR [rdx],r9d
 inc rdi
 add rdx,4
 dec rsi
 jmp .loop_16
.done:
 ret
.fail:
 xor eax,eax
 ret
.size rattle_bink_sign4_sse2,.-rattle_bink_sign4_sse2
.section .rodata
.p2align 4
.neg: .fill 16,1,0x88
.lo: .fill 4,4,8
.hi: .fill 4,4,128
.f32: .fill 4,4,0x3f800000
.bf16: .fill 4,4,0x3f803f80
.f16: .fill 4,4,0x3c003c00
.section .note.GNU-stack,"",@progbits
