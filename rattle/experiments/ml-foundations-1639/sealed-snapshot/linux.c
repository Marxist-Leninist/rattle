// SPDX-License-Identifier: Apache-2.0
#define _GNU_SOURCE
#include "abi.h"
#include <errno.h>
#include <fcntl.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

enum { MAX_BYTES = 16 * 1024 * 1024, MAX_PATH = 4096 };
static const int seals = F_SEAL_WRITE | F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_SEAL;
struct snapshot { int fd; const uint8_t *map; size_t len; };

static int copy_snapshot(int src, int dst, size_t origin, size_t size) {
    uint8_t buffer[16384];
    size_t at = 0;
    while (at < size) {
        const size_t limit = size - at < sizeof buffer ? size - at : sizeof buffer;
        ssize_t rd;
        do { rd = pread(src, buffer, limit, (off_t)(origin + at)); } while (rd < 0 && errno == EINTR);
        if (rd < 0) return errno;
        if (rd == 0) return ESTALE;
        for (size_t done = 0; done < (size_t)rd;) {
            ssize_t wr;
            do { wr = pwrite(dst, buffer + done, (size_t)rd - done, (off_t)(at + done)); }
            while (wr < 0 && errno == EINTR);
            if (wr < 0) return errno;
            if (wr == 0) return EIO;
            done += (size_t)wr;
        }
        at += (size_t)rd;
    }
    return 0;
}

static int same_observation(const struct stat *a, const struct stat *b) {
    return a->st_size == b->st_size &&
        a->st_mtim.tv_sec == b->st_mtim.tv_sec && a->st_mtim.tv_nsec == b->st_mtim.tv_nsec &&
        a->st_ctim.tv_sec == b->st_ctim.tv_sec && a->st_ctim.tv_nsec == b->st_ctim.tv_nsec;
}

static int32_t open_impl(const uint8_t *path, size_t n, size_t cap, int region,
                         size_t origin, uintptr_t *handle, size_t *len) {
    *handle = 0;
    *len = 0;
    if (n < 2 || n > MAX_PATH || path[0] != '/' || path[n-1] ||
        memchr(path, 0, n-1) || cap > MAX_BYTES) return EINVAL;
    int src = open((const char *)path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
    if (src < 0) return errno;
    int dst = -1, error = 0;
    struct stat before, after;
    size_t size = 0;
    struct snapshot *snap = NULL;
    if (fstat(src, &before) < 0) { error = errno; goto fail; }
    if (!S_ISREG(before.st_mode)) { error = EINVAL; goto fail; }
    if (before.st_size < 0) { error = EFBIG; goto fail; }
    size = (size_t)before.st_size;
    if (region) {
        // Prove the offsets fit before any addition or cast to signed off_t.
        if (origin > size || cap > size - origin) { error = ERANGE; goto fail; }
        size = cap;
    } else if (size > cap) { error = EFBIG; goto fail; }
    dst = memfd_create("rattle-readonly-snapshot", MFD_CLOEXEC | MFD_ALLOW_SEALING);
    if (dst < 0) { error = errno; goto fail; }
    error = copy_snapshot(src, dst, origin, size);
    if (error) goto fail;
    if (fstat(src, &after) < 0) { error = errno; goto fail; }
    if (!same_observation(&before, &after)) { error = ESTALE; goto fail; }
    if (fcntl(dst, F_ADD_SEALS, seals) < 0) { error = errno; goto fail; }
    const int actual = fcntl(dst, F_GET_SEALS);
    if (actual < 0) { error = errno; goto fail; }
    if ((actual & seals) != seals) { error = EIO; goto fail; }
    snap = calloc(1, sizeof(*snap));
    if (!snap) { error = ENOMEM; goto fail; }
    if (size) {
        void *mapping = mmap(NULL, size, PROT_READ, MAP_SHARED, dst, 0);
        if (mapping == MAP_FAILED) { error = errno; goto fail; }
        snap->map = mapping;
    }
    snap->fd = dst;
    snap->len = size;
    *handle = (uintptr_t)snap;
    *len = size;
    close(src);
    return 0;
fail:
    free(snap);
    if (dst >= 0) close(dst);
    close(src);
    return error;
}

int32_t rt_snapshot_open(const uint8_t *path, size_t n, size_t cap,
                         uintptr_t *handle, size_t *len) {
    return open_impl(path, n, cap, 0, 0, handle, len);
}

int32_t rt_snapshot_open_region(const uint8_t *path, size_t n, size_t offset,
                                size_t count, uintptr_t *handle, size_t *len) {
    return open_impl(path, n, count, 1, offset, handle, len);
}

int32_t rt_snapshot_copy(uintptr_t handle, size_t at, uint8_t *dst, size_t n) {
    const struct snapshot *snap = (const struct snapshot *)handle;
    if (!snap || at > snap->len || n > snap->len - at) return EINVAL;
    if (n) memcpy(dst, snap->map + at, n);
    return 0;
}

void rt_snapshot_close(uintptr_t handle) {
    struct snapshot *snap = (struct snapshot *)handle;
    if (snap) {
        if (snap->len) munmap((void *)snap->map, snap->len);
        close(snap->fd);
        free(snap);
    }
}
