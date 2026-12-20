// SPDX-License-Identifier: Apache-2.0
/* Deterministic mock host for the Rattle ownership state machine.
 * It creates no processes and never signals or closes a real descriptor. */
#include <stdint.h>
#include <stddef.h>

static int mode;
static int waits;
static int stops;
static int closes;

void rt_mock_reset(int32_t new_mode) {
    mode = new_mode;
    waits = stops = closes = 0;
}

int32_t rt_mock_count(int32_t which) {
    return which == 0 ? waits : (which == 1 ? stops : closes);
}

int32_t rt_child_spawn(const uint8_t *data, size_t len, int32_t *pidfd) {
    (void)data;
    (void)len;
    *pidfd = 7; /* A fake handle, not an operating-system file descriptor. */
    return 12345;
}

int32_t rt_child_wait(int32_t pid, int32_t poll) {
    (void)pid;
    (void)poll;
    waits++;
    if (mode == 0 && waits == 1) return -10; /* ECHILD */
    if (mode == 1 && waits == 1) return 0;   /* running before signal */
    return 1; /* A repeated wait would falsely report a different child exited. */
}

int32_t rt_child_stop(int32_t pid, int32_t *pidfd, int32_t force) {
    (void)pid;
    (void)pidfd;
    (void)force;
    stops++;
    return 10; /* ECHILD */
}

void rt_child_release(int32_t fd) {
    if (fd >= 0) closes++;
}
