/* SPDX-License-Identifier: Apache-2.0 */
#ifndef RATTLE_PREFIX_MOMENTS_H
#define RATTLE_PREFIX_MOMENTS_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Arrays must be valid, aligned and nonoverlapping for their full declared
 * extents. The output requires exclusive mutable access for this call.
 * Returns 1 iff n <= 64 and each input[0..n] value is at most 512.
 * On success writes {n, sum, sum_of_squares}; on failure changes no output.
 * The endpoint n is excluded. n == 0 succeeds with three zero outputs. */
uint8_t rattle_prefix_moments(const uint16_t input[64], uint64_t n, uint64_t out[3]);
#ifdef __cplusplus
}
#endif
#endif
