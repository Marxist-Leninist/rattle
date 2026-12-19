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
# Make flags live across each candidate; CF, PF, AF, ZF, SF, OF are checked.
.globl v2_test_flags
.type v2_test_flags,@function
v2_test_flags:
    push %rbx
    mov %rdx,%rbx
    cmp %rdi,%rsi
    pushfq
    pop %r11
    call *%rbx
    pushfq
    pop %rax
    xor %r11,%rax
    and $0x8d5,%eax
    pop %rbx
    ret
.size v2_test_flags, .-v2_test_flags
.section .note.GNU-stack,"",@progbits
