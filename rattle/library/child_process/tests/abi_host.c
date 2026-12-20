// SPDX-License-Identifier: Apache-2.0
/* Linked instead of linux.c. No process or descriptor is touched. */
#include "../abi.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static enum {
    FIRST, FIRST_POLL, FIRST_WAIT, FIRST_CLOSE, SECOND, TERM_POLL, TERM,
    KILL_POLL, KILL_CHILD, SECOND_WAIT, SECOND_CLOSE, DENIED, DONE
} step;

#define CHECK(expr) do { if (!(expr)) { \
    fprintf(stderr, "ABI test failed at step %d on %s\n", (int)step, #expr); \
    exit(1); \
} } while (0)

int32_t rt_child_spawn(const uint8_t *data, size_t len, int32_t *pidfd) {
    static const uint8_t first[] = "/abi-check\0two words\0\0$HOME * ; echo\0";
    CHECK(data && pidfd && *pidfd == -1);
    if (step == FIRST) {
        CHECK(len == sizeof first && !memcmp(data, first, len));
        *pidfd = 0;
        step = FIRST_POLL;
        return 1193046;
    }
    if (step == SECOND) {
        CHECK(len == sizeof "/retry" && !memcmp(data, "/retry", len));
        *pidfd = -24;
        step = TERM_POLL;
        return 1193047;
    }
    CHECK(step == DENIED && len == sizeof "/denied" && !memcmp(data, "/denied", len));
    step = DONE;
    return -13;
}

int32_t rt_child_wait(int32_t pid, int32_t poll) {
    if (step == FIRST_POLL) {
        CHECK(pid == 1193046 && poll == 1);
        step = FIRST_WAIT;
        return -11;
    }
    if (step == FIRST_WAIT) {
        CHECK(pid == 1193046 && poll == 0);
        step = FIRST_CLOSE;
        return 256;
    }
    CHECK(pid == 1193047);
    if (step == TERM_POLL || step == KILL_POLL) {
        CHECK(poll == 1);
        step = step == TERM_POLL ? TERM : KILL_CHILD;
        return 0;
    }
    CHECK(step == SECOND_WAIT && poll == 0);
    step = SECOND_CLOSE;
    return 256 + 9;
}

int32_t rt_child_stop(int32_t pid, int32_t *pidfd, int32_t force) {
    CHECK(pid == 1193047 && pidfd);
    if (step == TERM) {
        CHECK(*pidfd == -24 && force == 0);
        *pidfd = 274960;
        step = KILL_POLL;
        return 1;
    }
    CHECK(step == KILL_CHILD && *pidfd == 274960 && force == 1);
    step = SECOND_WAIT;
    return 0;
}

void rt_child_release(int32_t fd) {
    if (fd == -1) return; /* Drop after an already collected result. */
    if (step == FIRST_CLOSE) {
        CHECK(fd == 0);
        step = SECOND;
    } else {
        CHECK(step == SECOND_CLOSE && fd == 274960);
        step = DENIED;
    }
}
