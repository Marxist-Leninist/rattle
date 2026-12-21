.text
.globl v2_clz
.type v2_clz,@function
v2_clz:
    test %rdi,%rdi
    jz 1f
    bsr %rdi,%rax
    xor $63,%eax
    ret
1:  mov $64,%eax
    ret
.size v2_clz, .-v2_clz
.globl v2_ctz
.type v2_ctz,@function
v2_ctz:
    test %rdi,%rdi
    jz 1f
    bsf %rdi,%rax
    ret
1:  mov $64,%eax
    ret
.size v2_ctz, .-v2_ctz
.macro v2_shift label, insn
.globl \label
.type \label,@function
\label:
    pushfq
    mov %rdi,%rax
    mov %esi,%ecx
    \insn %cl,%rax
    popfq
    ret
.size \label, .-\label
.endm
v2_shift v2_shl, shl
v2_shift v2_shr, shr
v2_shift v2_sar, sar
# SysV x86-64: x in rdi, count in rsi, candidate in rdx, seed in rcx.
# Return seeded arithmetic flags in bits 16..31, final flags in bits 0..15.
.globl v2_test_flags
.type v2_test_flags,@function
v2_test_flags:
    push %r12
    pushfq
    pop %rax
    and $~0x8d5,%rax
    and $0x8d5,%ecx
    or %rcx,%rax
    push %rax
    popfq
    pushfq
    pop %r12
    call *%rdx
    pushfq
    pop %rax
    and $0x8d5,%eax
    and $0x8d5,%r12d
    shl $16,%r12d
    or %r12d,%eax
    pop %r12
    ret
.size v2_test_flags, .-v2_test_flags
.section .note.GNU-stack,"",@progbits
