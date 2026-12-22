#include "scalar_ffi.h"
#include <assert.h>
#include <stdio.h>
int main(void) {
    assert(rattle_ffi_v1_sum4(1, 2, 3, 4) == 10);
    assert(rattle_ffi_v1_sum4(UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX)
        == UINT64_C(17179869180));
    puts("PASS C scalar calls=2");
    return 0;
}
