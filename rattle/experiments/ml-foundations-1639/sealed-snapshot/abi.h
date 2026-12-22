// SPDX-License-Identifier: Apache-2.0
#ifndef RATTLE_SEALED_SNAPSHOT_ABI_H
#define RATTLE_SEALED_SNAPSHOT_ABI_H
#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#if !defined(__linux__) || !defined(__x86_64__) || !defined(__LP64__)
#error "requires x86-64 Linux LP64"
#endif
_Static_assert(CHAR_BIT == 8 && sizeof(size_t) == 8 && sizeof(uintptr_t) == 8, "Rattle ABI");
int32_t rt_snapshot_open(const uint8_t *, size_t, size_t, uintptr_t *, size_t *);
// Exact byte range in a stable regular file. Count remains capped at 16 MiB.
int32_t rt_snapshot_open_region(const uint8_t *, size_t, size_t, size_t, uintptr_t *, size_t *);
int32_t rt_snapshot_copy(uintptr_t, size_t, uint8_t *, size_t);
void rt_snapshot_close(uintptr_t);
#endif
