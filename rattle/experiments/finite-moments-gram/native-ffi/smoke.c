// SPDX-License-Identifier: Apache-2.0
#include "moments.h"

#define CHECK(expr) do { if (!(expr)) return __LINE__; } while (0)

int main(void) {
    CHECK(ffi_append_count(63) == 64);
    CHECK(ffi_append_count(64) == UINT64_MAX);
    CHECK(ffi_append_sum(32256, 512) == 32768);
    CHECK(ffi_append_square_sum(16515072, 512) == 16777216);
    CHECK(ffi_append_product_sum(16515072, 512, 512) == 16777216);
    CHECK(ffi_merge_count(1, 2) == 3);
    CHECK(ffi_merge_sum(1, 5) == 6);
    CHECK(ffi_merge_square_sum(1, 13) == 14);
    CHECK(ffi_merge_count(UINT64_MAX, 1) == UINT64_MAX);
    CHECK(ffi_scatter_nonnegative(2, 3, 4) == 0);
    CHECK(ffi_scatter_numerator(2, 3, 4) == UINT64_MAX);
    CHECK(ffi_scatter_numerator(3, 6, 14) == 6);
    CHECK(ffi_population_denominator(64) == 4096);
    CHECK(ffi_sample_denominator(64) == 4032);
    CHECK(ffi_covariance_magnitude(3, 6, 9, 14) == 12);
    CHECK(ffi_covariance_sign(3, 6, 9, 14) == 2);
    CHECK(ffi_gram_psd_gate(6, 24, 12) == 1);
    CHECK(ffi_gram_psd_gate(6, 24, 13) == 0);
    CHECK(ffi_gram_psd_gate(UINT64_MAX, 0, 0) == UINT64_MAX);
    return 0;
}
