// SPDX-License-Identifier: Apache-2.0
#ifndef RT_BF16_BRIDGE_H
#define RT_BF16_BRIDGE_H
#include <stdint.h>
#include <stddef.h>
uint32_t rt_bf16_pair_v1(uint32_t lo, uint32_t hi);
uint32_t rt_bf16_widen_v1(uint16_t);
uint64_t rt_bf16_range_v1(uint64_t size, uint64_t offset, uint64_t count);
int32_t rt_bf16_read_v1(const uint8_t *path, size_t path_bytes, uint64_t byte_offset,
                        uint16_t *out, size_t elements);
#endif
