.text
.global kernel_isr_entry
.type kernel_isr_entry, @function
kernel_isr_entry:
    /* Naked interrupt stub: save all 15 GPRs, preserve 16-byte stack alignment, no red zone, no Linux syscall */
    pushq %rax
    pushq %rbx
    pushq %rcx
    pushq %rdx
    pushq %rsi
    pushq %rdi
    pushq %rbp
    pushq %r8
    pushq %r9
    pushq %r10
    pushq %r11
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    movq %rsp, %rdi
    subq $8, %rsp
    call kernel_irq_dispatch
    addq $8, %rsp
    popq %r15
    popq %r14
    popq %r13
    popq %r12
    popq %r11
    popq %r10
    popq %r9
    popq %r8
    popq %rbp
    popq %rdi
    popq %rsi
    popq %rdx
    popq %rcx
    popq %rbx
    popq %rax
    iretq
.size kernel_isr_entry, .-kernel_isr_entry

.section .note.GNU-stack,"",@progbits
