/* SPDX-License-Identifier: Apache-2.0 */
/* NOT A BOOTLOADER: requires 64-bit mode and mapped writable stack. */
.section .text.entry,"ax",@progbits
.global _start
.type _start,@function
_start:
    cld
    mov %r12,%rdi
    and $-16,%rsp
    call core_entry
    ud2
.size _start,.-_start

/* Placeholder for structural integration fixture only. No linked Rattle core. */
.section .text.core,"ax",@progbits
.global core_entry
.type core_entry,@function
core_entry:
    ret
.size core_entry,.-core_entry
.section .note.GNU-stack,"",@progbits
