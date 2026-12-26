// SPDX-License-Identifier: Apache-2.0
#ifndef RATTLE_FINITE_MOMENTS_H
#define RATTLE_FINITE_MOMENTS_H
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// x, y are observations shifted by +256. UINT64_MAX signals a domain error.
// A zero predicate result means false, including for a failed PSD condition.
uint64_t ffi_append_count(uint64_t n);
uint64_t ffi_append_sum(uint64_t s, uint64_t x);
uint64_t ffi_append_square_sum(uint64_t q, uint64_t x);
uint64_t ffi_append_product_sum(uint64_t p, uint64_t x, uint64_t y);
uint64_t ffi_merge_count(uint64_t a, uint64_t b);
uint64_t ffi_merge_sum(uint64_t a, uint64_t b);
uint64_t ffi_merge_square_sum(uint64_t a, uint64_t b);
uint64_t ffi_scatter_nonnegative(uint64_t n, uint64_t s, uint64_t q);
uint64_t ffi_scatter_numerator(uint64_t n, uint64_t s, uint64_t q);
uint64_t ffi_population_denominator(uint64_t n);
uint64_t ffi_sample_denominator(uint64_t n);
uint64_t ffi_covariance_magnitude(uint64_t n, uint64_t sx, uint64_t sy, uint64_t prod);
uint64_t ffi_covariance_sign(uint64_t n, uint64_t sx, uint64_t sy, uint64_t prod);
uint64_t ffi_gram_psd_gate(uint64_t dx, uint64_t dy, uint64_t c);

#ifdef __cplusplus
}
#endif
#endif
