/* SPDX-License-Identifier: Apache-2.0 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#if !defined(__linux__) || !defined(__x86_64__) || !defined(__LP64__)
#error Linux x86-64 LP64 is required
#endif

struct weights {
    const uint8_t *data;
    size_t len;
};

int32_t rt_weights_open(int32_t fd, size_t expected, uintptr_t *handle) {
    *handle = 0;
    if (expected == 0 || expected > PTRDIFF_MAX) return EINVAL;
    /* Pin the descriptor before checking or mapping. The caller owns fd. */
    int pinned = fcntl(fd, F_DUPFD_CLOEXEC, 0);
    if (pinned < 0) return errno;
    int error = 0;
    int seals = fcntl(pinned, F_GET_SEALS);
    const int required = F_SEAL_SEAL | F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_WRITE;
    struct stat info;
    if (seals < 0) error = errno;
    else if ((seals & required) != required) error = EPERM;
    else if (fstat(pinned, &info) < 0) error = errno;
    else if (!S_ISREG(info.st_mode) || info.st_size < 0 ||
             (uintmax_t)info.st_size != expected) error = EINVAL;
    if (error) {
        close(pinned);
        return error;
    }
    struct weights *map = malloc(sizeof(*map));
    if (!map) {
        close(pinned);
        return ENOMEM;
    }
    void *data = mmap(NULL, expected, PROT_READ, MAP_SHARED, pinned, 0);
    error = data == MAP_FAILED ? errno : 0;
    close(pinned);
    if (error) {
        free(map);
        return error;
    }
    map->data = data;
    map->len = expected;
    *handle = (uintptr_t)map;
    return 0;
}

int32_t rt_weights_read(uintptr_t handle, size_t off, uint8_t *out, size_t len) {
    const struct weights *map = (const struct weights *)handle;
    if (!map || off > map->len || len > map->len - off) return EINVAL;
    if (len != 0) memcpy(out, map->data + off, len);
    return 0;
}
void rt_weights_drop(uintptr_t handle) {
    struct weights *map = (struct weights *)handle;
    if (map) {
        munmap((void *)map->data, map->len);
        free(map);
    }
}
