ENTRY(_start)
PHDRS {
  text PT_LOAD FLAGS(5); /* PF_R | PF_X */
  data PT_LOAD FLAGS(6); /* PF_R | PF_W */
}
SECTIONS {
  . = 0x100000;
  .text ALIGN(4096) : { *(.text*) } :text
  .rodata ALIGN(4096) : { *(.rodata*) } :text
  .data ALIGN(4096) : { *(.data*) } :data
  .bss ALIGN(4096) : { *(.bss*) } :data
}
