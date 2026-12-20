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
    if (mode == 2) return 0;
    if (mode == 3) return INT32_MIN;
    return 12345;
}

int32_t rt_child_wait(int32_t pid, int32_t poll) {
    (void)pid;
    (void)poll;
    waits++;
    if (mode == 0 && waits == 1) return -10; /* ECHILD */
    if (waits == 1) {
        switch (mode) {
        case 1: case 7: case 8: return 0; /* running before signal */
        case 4: return INT32_MIN;
        case 5: return 321; /* signal 65 is invalid on Linux x86-64 */
        case 6: return INT32_MAX;
        case 9: return 320; /* signal 64 */
        case 10: return 256; /* exit code 255 */
        case 11: return -4095; /* an ordinary retryable error */
        }
    }
    return 1; /* A repeated wait would falsely report a different child exited. */
}

int32_t rt_child_stop(int32_t pid, int32_t *pidfd, int32_t force) {
    (void)pid;
    (void)pidfd;
    (void)force;
    stops++;
    if (mode == 7) return -1;
    if (mode == 8) return 4096;
    return 10; /* ECHILD */
}

void rt_child_release(int32_t fd) {
    if (fd >= 0) closes++;
}
