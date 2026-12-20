// SPDX-License-Identifier: Apache-2.0
// Linux x86-64 glibc host for the single-child Rattle monitor. Link with
// the existing child_process/linux.c. The host owns exactly one wait handle.
#include "abi.h"
#include <errno.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static _Thread_local struct {
    int argc;
    char **argv;
    uint64_t limit, reported;
    struct timespec started, term_at;
    int32_t pid, fd, terminal;
    int configured, spawned, terminating, finished;
} run = { .fd = -1 };

// glibc calls .init_array with the process's original argument vector.
__attribute__((constructor))
static void remember_args(int argc, char **argv, char **envp) {
    (void)envp;
    run.argc = argc;
    run.argv = argv;
}

static int32_t usage(void) {
    fputs("Usage: monitor SECONDS /absolute/path [literal-argument ...]\n", stderr);
    return 2;
}

int32_t sg_setup(void) {
    if (run.configured || run.finished) return -EINVAL;
    if (run.argc < 3) return usage();
    const unsigned char *p = (const unsigned char *)run.argv[1];
    if (*p == '+') ++p;
    uint64_t n = 0;
    for (; *p; ++p) {
        if (*p < '0' || *p > '9') return usage();
        uint64_t digit = *p - '0';
        if (n > (UINT64_MAX - digit) / 10) return usage();
        n = n * 10 + digit;
    }
    if (!n) return usage();
    run.limit = n;
    run.configured = 1;
    return 0;
}

static void close_handle(void) {
    int32_t fd = run.fd;
    run.fd = -1;
    if (fd >= 0) rt_child_release(fd);
}

int32_t sg_spawn(void) {
    if (!run.configured || run.spawned || run.finished) return -EINVAL;
    if (run.argv[2][0] != '/') return -EINVAL;
    if (run.argc - 2 > 4096) return -E2BIG;
    size_t len = 0;
    for (int i = 2; i < run.argc; ++i) {
        size_t n = strlen(run.argv[i]);
        if (n >= SIZE_MAX - len) return -E2BIG;
        len += n + 1;
    }
    uint8_t *data = malloc(len);
    if (!data) return -ENOMEM;
    size_t at = 0;
    for (int i = 2; i < run.argc; ++i) {
        size_t n = strlen(run.argv[i]) + 1;
        memcpy(data + at, run.argv[i], n);
        at += n;
    }
    if (clock_gettime(CLOCK_MONOTONIC, &run.started) != 0) {
        int saved = errno;
        free(data);
        return -saved;
    }
    int32_t pid = rt_child_spawn(data, len, &run.fd);
    free(data);
    if (pid <= 0) {
        close_handle();
        return pid < 0 && pid >= -4095 ? pid : -EIO;
    }
    run.pid = pid;
    run.spawned = 1;
    return 0;
}

static int32_t retire(int32_t status) {
    run.pid = 0;
    run.terminal = status;
    close_handle();
    return status;
}

static int32_t observe(int32_t poll) {
    if (!run.spawned || run.finished) return -ECHILD;
    if (run.terminal) return run.terminal;
    int32_t status = rt_child_wait(run.pid, poll);
    if (status < -4095 || status > 320) return retire(-EIO);
    if (status == -ECHILD || status > 0) return retire(status);
    return status == 0 && !poll ? -EIO : status;
}

int32_t sg_poll(void) { return observe(1); }
int32_t sg_reap(void) { return observe(0); }

int32_t sg_stop(int32_t force) {
    if (force != 0 && force != 1) return -EINVAL;
    int32_t status = sg_poll();
    if (status < 0) return status;
    if (!status) {
        int32_t err = rt_child_stop(run.pid, &run.fd, force);
        if (err == ECHILD) return retire(-ECHILD);
        if (err) return err > 0 && err <= 4095 ? -err : -EIO;
    }
    if (!force && !run.terminating) {
        if (clock_gettime(CLOCK_MONOTONIC, &run.term_at) != 0) return -errno;
        run.terminating = 1;
    }
    return 0;
}

static int32_t elapsed(struct timespec from, uint64_t *seconds, long *nanos) {
    struct timespec now;
    if (clock_gettime(CLOCK_MONOTONIC, &now) != 0) return -errno;
    if (now.tv_sec < from.tv_sec ||
        (now.tv_sec == from.tv_sec && now.tv_nsec < from.tv_nsec)) return -EIO;
    *seconds = (uint64_t)now.tv_sec - (uint64_t)from.tv_sec;
    *nanos = now.tv_nsec - from.tv_nsec;
    if (*nanos < 0) {
        --*seconds;
        *nanos += 1000000000L;
    }
    return 0;
}

int32_t sg_deadline(void) {
    if (!run.spawned || run.finished) return -EINVAL;
    uint64_t sec = 0;
    long ns = 0;
    int32_t err = elapsed(run.started, &sec, &ns);
    if (err) return err;
    if (sec >= run.limit) {
        fprintf(stderr, "Deadline reached after %" PRIu64 " s. Requesting termination.\n", sec);
        return 1;
    }
    if (sec > run.reported) {
        fprintf(stderr, "Child running for %" PRIu64 " s\n", sec);
        run.reported = sec;
    }
    return 0;
}

int32_t sg_grace(void) {
    if (!run.terminating || run.finished) return -EINVAL;
    uint64_t sec = 0;
    long ns = 0;
    int32_t err = elapsed(run.term_at, &sec, &ns);
    if (err) return err;
    return sec || ns >= 500000000L;
}

int32_t sg_pause(void) {
    struct timespec left = { .tv_nsec = 20000000L };
    while (nanosleep(&left, &left) != 0)
        if (errno != EINTR) return -errno;
    return 0;
}

uint8_t sg_release(int32_t code) {
    if (run.pid > 0 && !run.finished) (void)sg_poll();
    close_handle();
    run.finished = 1;
    if (code < 0 || code > 255) {
        int err = code < 0 && code >= -4095 ? -code : EIO;
        fprintf(stderr, "Child operation failed with errno %d\n", err);
        return 125;
    }
    return (uint8_t)code;
}
