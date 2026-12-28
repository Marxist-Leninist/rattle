// Copyright 2026 Open Rattle contributors
// SPDX-License-Identifier: Apache-2.0

// Prints where each member of Linux's `struct stat` and `struct statx` is and how big: the layout that
// `files/status.rt` writes bytes for. `std_windows.sh` compiles this with the C compiler of the machine (x86-64
// Linux, glibc), runs it, and gives its output to the helper program, which fills the structs from
// `files/status.rt` with distinctive values and reads each member back at the offset printed here. One line for
// each member: `KIND NAME OFFSET SIZE`, with KIND `stat` or `statx`; the size of the whole struct is the line `KIND
// SIZE 0 SIZEOF`.

#define _GNU_SOURCE
#include <fcntl.h>
#include <stddef.h>
#include <stdio.h>
#include <sys/stat.h>

#define STAT(member) \
    printf("stat %s %zu %zu\n", #member, offsetof(struct stat, member), sizeof(((struct stat *)0)->member))
#define STATX(member) \
    printf("statx %s %zu %zu\n", #member, offsetof(struct statx, member), sizeof(((struct statx *)0)->member))

int main(void) {
    printf("stat SIZE 0 %zu\n", sizeof(struct stat));
    STAT(st_dev);
    STAT(st_ino);
    STAT(st_nlink);
    STAT(st_mode);
    STAT(st_uid);
    STAT(st_gid);
    STAT(st_rdev);
    STAT(st_size);
    STAT(st_blksize);
    STAT(st_blocks);
    STAT(st_atim.tv_sec);
    STAT(st_atim.tv_nsec);
    STAT(st_mtim.tv_sec);
    STAT(st_mtim.tv_nsec);
    STAT(st_ctim.tv_sec);
    STAT(st_ctim.tv_nsec);
    printf("statx SIZE 0 %zu\n", sizeof(struct statx));
    STATX(stx_mask);
    STATX(stx_blksize);
    STATX(stx_attributes);
    STATX(stx_nlink);
    STATX(stx_uid);
    STATX(stx_gid);
    STATX(stx_mode);
    STATX(stx_ino);
    STATX(stx_size);
    STATX(stx_blocks);
    STATX(stx_attributes_mask);
    STATX(stx_atime.tv_sec);
    STATX(stx_atime.tv_nsec);
    STATX(stx_btime.tv_sec);
    STATX(stx_btime.tv_nsec);
    STATX(stx_ctime.tv_sec);
    STATX(stx_ctime.tv_nsec);
    STATX(stx_mtime.tv_sec);
    STATX(stx_mtime.tv_nsec);
    STATX(stx_rdev_major);
    STATX(stx_rdev_minor);
    STATX(stx_dev_major);
    STATX(stx_dev_minor);
    return 0;
}
