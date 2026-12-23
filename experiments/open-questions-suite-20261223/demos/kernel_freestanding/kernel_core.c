#include <stdint.h>
static volatile uint64_t irq_ticks = 0;
void kernel_irq_dispatch(uint64_t *frame_rsp) {
    if (frame_rsp) irq_ticks += 1;
}
void _start(void) {
    uint64_t dummy = 0;
    kernel_irq_dispatch(&dummy);
    for (;;) { __asm__ volatile ("hlt"); }
}
