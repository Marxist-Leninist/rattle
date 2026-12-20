// SPDX-License-Identifier: Apache-2.0
#ifndef RATTLE_CHILD_PROCESS_ABI_H
#define RATTLE_CHILD_PROCESS_ABI_H

/* Forced in before linux.c. Enable the same glibc declarations before the
 * first system header, including posix_spawn_file_actions_addclosefrom_np. */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <limits.h>
#include <stddef.h>
#include <stdint.h>

#if !defined(__linux__) || !defined(__x86_64__) || !defined(__LP64__)
#error "The child process ABI requires x86-64 Linux LP64"
#endif
_Static_assert(CHAR_BIT == 8 && sizeof(uint8_t) == 1, "Rattle u8");
_Static_assert(sizeof(int32_t) == 4 && _Alignof(int32_t) == 4, "Rattle i32");
_Static_assert(sizeof(size_t) == 8 && _Alignof(size_t) == 8, "Rattle usize");
_Static_assert(sizeof(void *) == 8 && _Alignof(void *) == 8, "Rattle reference");

/* Rattle expands &[u8] to two C arguments. The final pointer is &mut i32. */
int32_t rt_child_spawn(const uint8_t *data, size_t len, int32_t *pidfd);
int32_t rt_child_wait(int32_t pid, int32_t poll);
int32_t rt_child_stop(int32_t pid, int32_t *pidfd, int32_t force);
void rt_child_release(int32_t fd);
#endif
