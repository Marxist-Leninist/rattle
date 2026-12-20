// SPDX-License-Identifier: Apache-2.0
// The two formats in wakeup.c require only C99. Do not require glibc 2.38's
// C23 scanf ABI when building on a newer glibc for Debian 12.
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <stdio.h>
extern int sg_scan(const char *, const char *, ...) __asm__("__isoc99_sscanf")
    __attribute__((format(scanf, 2, 3)));
#define sscanf sg_scan
