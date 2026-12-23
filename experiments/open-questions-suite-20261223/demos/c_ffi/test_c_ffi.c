#include <assert.h>
#include <stdio.h>
#include "rattle_openq.h"
extern uint64_t c_xor_fold(uint64_t a, uint64_t b);
int main(void) {
    assert(rattle_oq_effect_subsumes(1, 3, 0, 1, 0, 0) == 1);
    assert(rattle_oq_effect_subsumes(4, 3, 0, 0, 0, 0) == 0);
    assert(rattle_oq_ct_select_u64(1, 0x123456789ULL, 0x987654321ULL) == 0x123456789ULL);
    assert(rattle_oq_ct_select_u64(0, 0x123456789ULL, 0x987654321ULL) == 0x987654321ULL);
    assert(rattle_oq_quorum_safe(4, 3, 3, 1, 1) == 1);
    assert(rattle_oq_quorum_safe(3, 2, 2, 1, 1) == 0);
    assert(rattle_oq_interop_slice_valid(0x1000, 8, 24, 32, 8) == 1);
    assert(rattle_oq_interop_slice_valid(0x1000, 16, 24, 32, 8) == 0);
    assert(rattle_oq_kernel_page_wx_valid(0x100000, 0x100000, 0x1000, 0x10000000, 1, 0, 0) == 1);
    assert(rattle_oq_kernel_page_wx_valid(0x100000, 0x100000, 0x1000, 0x10000000, 1, 1, 0) == 0);
    assert(rattle_oq_verdict_cache_valid(1, 1, 1, 1, 1) == 1);
    assert(rattle_oq_verdict_cache_valid(1, 1, 0, 1, 1) == 0);
    uint64_t folded = c_xor_fold(0xAA55, 0x00FF);
    assert(rattle_oq_ct_select_u64(1, folded, 0) == folded);
    printf("C_FFI_LIVE_PASS: folded=0x%lx all_13_assertions_ok\n", (unsigned long)folded);
    return 0;
}
