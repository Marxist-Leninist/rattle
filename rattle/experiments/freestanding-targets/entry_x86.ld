/* SPDX-License-Identifier: Apache-2.0 */
ENTRY(_start)
PHDRS { code PT_LOAD FLAGS(5); }
SECTIONS {
    . = 0x100000;
    .text : ALIGN(4096) {
        KEEP(*(.text.entry))
        *(.text.core)
    } :code
    /DISCARD/ : { *(.note.GNU-stack) }
}
