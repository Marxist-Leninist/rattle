// SPDX-License-Identifier: Apache-2.0
// Link-time stand-ins for exceptional results from the existing child ABI.
// These tests exercise host.c only, separately from monitor integration tests.
#include "abi.h"
#include <assert.h>
#include <errno.h>
#include <string.h>
#include <pthread.h>

int32_t sg_setup(void);
int32_t sg_spawn(void);
int32_t sg_grace(void);
int32_t sg_deadline(void);
int32_t sg_stop(int32_t);
int32_t sg_poll(void);
int32_t sg_reap(void);
uint8_t sg_release(int32_t);

static int32_t spawned = 47, waited = 0, stopped = 0;
static unsigned waits, stops, closes;
static int32_t descriptor;

int32_t rt_child_spawn(const uint8_t *data, size_t n, int32_t *fd) {
    assert(n > 1 && data[0] == '/' && !data[n - 1]);
    *fd = descriptor;
    return spawned;
}
int32_t rt_child_wait(int32_t pid, int32_t poll) {
    assert(pid == spawned && (poll == 0 || poll == 1));
    ++waits;
    return waited;
}
int32_t rt_child_stop(int32_t pid, int32_t *fd, int32_t force) {
    assert(pid == spawned && *fd == descriptor && (force == 0 || force == 1));
    ++stops;
    return stopped;
}
void rt_child_release(int32_t fd) {
    assert(fd == descriptor);
    assert(++closes == 1);
}
static void *other_thread(void *unused) {
    assert(!unused);
    assert(sg_poll() == -ECHILD && sg_stop(1) == -ECHILD && sg_reap() == -ECHILD);
    assert(sg_spawn() == -EINVAL && sg_grace() == -EINVAL && sg_deadline() == -EINVAL);
    assert(sg_release(INT32_MIN) == 125);
    return NULL;
}

int main(int argc, char **argv) {
    assert(argc == 4);
    const char *test = argv[3];
    assert(sg_spawn() == -EINVAL && sg_deadline() == -EINVAL && sg_poll() == -ECHILD);
    assert(sg_setup() == 0 && sg_setup() == -EINVAL);
    if (!strcmp(test, "bad-spawn")) {
        spawned = INT32_MIN;
        assert(sg_spawn() == -EIO && closes == 1);
        assert(sg_release(INT32_MIN) == 125 && closes == 1);
        return 0;
    }
    if (!strcmp(test, "missing-fd")) descriptor = -EMFILE;
    assert(sg_spawn() == 0 && sg_spawn() == -EINVAL);
    assert(sg_grace() == -EINVAL && sg_stop(2) == -EINVAL && !stops && !waits);
    if (!strcmp(test, "wait-echild") || !strcmp(test, "bad-wait")) {
        waited = !strcmp(test, "wait-echild") ? -ECHILD : 321;
        int32_t expected = waited < 0 ? -ECHILD : -EIO;
        assert(sg_poll() == expected && sg_reap() == expected && sg_stop(1) == expected);
        assert(waits == 1 && !stops && closes == 1);
    } else if (!strcmp(test, "stop-echild")) {
        stopped = ECHILD;
        assert(sg_stop(0) == -ECHILD && sg_poll() == -ECHILD && sg_stop(1) == -ECHILD);
        assert(stops == 1 && waits == 1 && closes == 1);
    } else if (!strcmp(test, "bad-stop")) {
        stopped = INT32_MIN;
        assert(sg_stop(0) == -EIO && stops == 1);
    } else if (!strcmp(test, "bad-reap")) {
        assert(sg_reap() == -EIO);
    } else if (!strcmp(test, "tls")) {
        pthread_t t;
        assert(!pthread_create(&t, NULL, other_thread, NULL));
        assert(!pthread_join(t, NULL));
        assert(!waits && !stops && !closes);
        waited = 1;
        assert(sg_poll() == 1 && closes == 1);
    } else {
        assert(!strcmp(test, "missing-fd") || !strcmp(test, "fd-zero"));
        waited = 256;
        assert(sg_poll() == 256 && sg_reap() == 256);
        assert(sg_stop(1) == 0 && waits == 1 && !stops);
    }
    for (int32_t code = 0; code <= 255; ++code) assert(sg_release(code) == code);
    assert(sg_release(-1) == 125 && sg_release(256) == 125);
    assert(closes == (unsigned)(descriptor >= 0));
    return 0;
}
