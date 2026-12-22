// SPDX-License-Identifier: Apache-2.0
#include "linux.c"
#include <assert.h>
#include <stdio.h>
int main(int argc, char **argv) {
    assert(argc == 2);
    uintptr_t handle;
    size_t len;
    assert(rt_snapshot_open((const uint8_t *)argv[1], strlen(argv[1]) + 1, 8, &handle, &len) == 0);
    assert(len == 8);
    const struct snapshot *snap = (const struct snapshot *)handle;
    assert((fcntl(snap->fd, F_GET_SEALS) & seals) == seals);
    assert(pwrite(snap->fd, "x", 1, 0) == -1 && errno == EPERM);
    assert(ftruncate(snap->fd, 4) == -1 && errno == EPERM);
    assert(ftruncate(snap->fd, 9) == -1 && errno == EPERM);
    assert(mmap(NULL, len, PROT_READ | PROT_WRITE, MAP_SHARED, snap->fd, 0) == MAP_FAILED);
    int fd = open(argv[1], O_WRONLY | O_TRUNC | O_CLOEXEC);
    assert(fd >= 0);
    assert(write(fd, "12345678", 8) == 8);
    assert(close(fd) == 0);
    uint8_t out[8];
    assert(rt_snapshot_copy(handle, 0, out, sizeof out) == 0);
    assert(!memcmp(out, "abcdefgh", 8));
    rt_snapshot_close(handle);
    puts("PASS seal against writes/growth/shrink/writable mapping; source mutation leaves snapshot unchanged");
}
