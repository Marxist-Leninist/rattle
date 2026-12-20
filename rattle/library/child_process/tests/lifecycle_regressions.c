// SPDX-License-Identifier: Apache-2.0
/*
 * Focused native regressions for the canonical child_process host bridge.
 *
 * Run from rattle/library/child_process:
 *
 *   cc -std=c11 -O2 -Wall -Wextra -Werror -pthread \
 *     linux.c tests/lifecycle_regressions.c -Wl,--wrap=syscall \
 *     -o /tmp/rattle-child-process-regressions
 *   /tmp/rattle-child-process-regressions
 *
 * GNU ld's --wrap injects failures at link time. Production code contains no
 * test hooks. Fixtures execute only /bin/true and a bounded /bin/sleep.
 */
#define _GNU_SOURCE
#include <dirent.h>
#include <errno.h>
#include <signal.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/syscall.h>
#include <unistd.h>

int32_t rt_child_spawn(const uint8_t *data, size_t len, int32_t *fd);
int32_t rt_child_wait(int32_t pid, int32_t poll);
int32_t rt_child_stop(int32_t pid, int32_t *fd, int32_t force);
void rt_child_release(int32_t fd);
long __real_syscall(long number, ...);

static int emfile_remaining;
static int open_eintr_remaining;
static int signal_eintr_remaining;
static int child_open_calls;
static int send_calls;

static const uint8_t true_command[] = "/bin/true";
static const uint8_t sleep_command[] = "/bin/sleep\0005";

static void clear_faults(void)
{
    emfile_remaining = 0;
    open_eintr_remaining = 0;
    signal_eintr_remaining = 0;
    child_open_calls = 0;
    send_calls = 0;
}

long __wrap_syscall(long number, ...)
{
    va_list arguments;
    va_start(arguments, number);
    if (number == SYS_pidfd_open) {
        int pid = va_arg(arguments, int);
        unsigned flags = va_arg(arguments, unsigned);
        va_end(arguments);
        /* A possible self-pidfd capability preflight is not the target. */
        if (pid != getpid()) {
            ++child_open_calls;
            if (emfile_remaining > 0) {
                --emfile_remaining;
                errno = EMFILE;
                return -1;
            }
            if (open_eintr_remaining > 0) {
                --open_eintr_remaining;
                errno = EINTR;
                return -1;
            }
        }
        return __real_syscall(number, pid, flags);
    }
    if (number == SYS_pidfd_send_signal) {
        int fd = va_arg(arguments, int);
        int signal_number = va_arg(arguments, int);
        void *info = va_arg(arguments, void *);
        unsigned flags = va_arg(arguments, unsigned);
        va_end(arguments);
        ++send_calls;
        if (signal_eintr_remaining > 0) {
            --signal_eintr_remaining;
            errno = EINTR;
            return -1;
        }
        return __real_syscall(number, fd, signal_number, info, flags);
    }
    va_end(arguments);
    errno = ENOSYS;
    return -1;
}

static void cleanup(int32_t pid, int32_t *fd)
{
    emfile_remaining = open_eintr_remaining = signal_eintr_remaining = 0;
    if (pid > 0) {
        (void)rt_child_stop(pid, fd, 1);
        (void)rt_child_wait(pid, 0);
    }
    rt_child_release(*fd);
    *fd = -1;
}

static int failure(const char *test, const char *detail)
{
    fprintf(stderr, "FAIL %s: %s\n", test, detail);
    return 1;
}

static int descriptor_count(void)
{
    DIR *directory = opendir("/proc/self/fd");
    if (directory == NULL)
        return -1;
    int count = 0;
    struct dirent *entry;
    while ((entry = readdir(directory)) != NULL) {
        if (strcmp(entry->d_name, ".") != 0 && strcmp(entry->d_name, "..") != 0)
            ++count;
    }
    closedir(directory);
    return count;
}

static int sigchld_rejection(void)
{
    const char *name = "pre_spawn_sigchld_rejection";
    struct sigaction saved, changed;
    if (sigaction(SIGCHLD, NULL, &saved) < 0)
        return failure(name, "cannot read signal disposition");

    for (int mode = 0; mode < 2; ++mode) {
        memset(&changed, 0, sizeof(changed));
        sigemptyset(&changed.sa_mask);
        changed.sa_handler = mode == 0 ? SIG_IGN : SIG_DFL;
        changed.sa_flags = mode == 0 ? 0 : SA_NOCLDWAIT;
        if (sigaction(SIGCHLD, &changed, NULL) < 0)
            return failure(name, "cannot set isolated test disposition");

        int32_t fd = -1;
        int32_t pid = rt_child_spawn(true_command, sizeof(true_command), &fd);
        if (sigaction(SIGCHLD, &saved, NULL) < 0) {
            cleanup(pid, &fd);
            return failure(name, "cannot restore parent disposition");
        }
        int rejected = pid == -ENOTSUP && fd < 0;
        cleanup(pid, &fd);
        if (!rejected)
            return failure(name, mode == 0 ? "SIG_IGN was accepted" : "SA_NOCLDWAIT was accepted");
    }
    puts("PASS pre_spawn_sigchld_rejection");
    return 0;
}

static int post_spawn_recovery(void)
{
    const char *name = "post_spawn_pidfd_emfile_recovery";
    clear_faults();
    emfile_remaining = 1;
    int32_t fd = -1;
    int32_t pid = rt_child_spawn(sleep_command, sizeof(sleep_command), &fd);
    int retained = pid > 0 && fd == -EMFILE && emfile_remaining == 0;
    if (!retained) {
        cleanup(pid, &fd);
        return failure(name, "successful spawn did not retain PID and pidfd error");
    }
    int32_t stopped = rt_child_stop(pid, &fd, 0);
    int acquired = fd >= 0 && child_open_calls == 2;
    int32_t status = rt_child_wait(pid, 0);
    rt_child_release(fd);
    if (stopped != 0 || !acquired || status != 256 + SIGTERM)
        return failure(name, "cancellation did not reacquire, signal, and reap");
    puts("PASS post_spawn_pidfd_emfile_recovery");
    return 0;
}

static int fd_count_repeated(void)
{
    const char *name = "descriptor_count_repeated_spawn_wait";
    clear_faults();
    int before = descriptor_count();
    if (before < 0)
        return failure(name, "cannot inspect /proc/self/fd");
    for (int i = 0; i < 32; ++i) {
        int32_t fd = -1;
        int32_t pid = rt_child_spawn(true_command, sizeof(true_command), &fd);
        if (pid <= 0 || fd < 0) {
            cleanup(pid, &fd);
            return failure(name, "fixture spawn or pidfd acquisition failed");
        }
        int32_t status = rt_child_wait(pid, 0);
        rt_child_release(fd);
        if (status != 1)
            return failure(name, "fixture did not exit successfully");
        if (descriptor_count() != before)
            return failure(name, "descriptor count changed after completed pair");
    }
    printf("PASS descriptor_count_repeated_spawn_wait: 32 pairs, %d descriptors before/after\n", before);
    return 0;
}

static int interrupted_pidfd_calls(void)
{
    const char *name = "interrupted_pidfd_syscalls";
    clear_faults();
    open_eintr_remaining = 2;
    int32_t fd = -1;
    int32_t pid = rt_child_spawn(true_command, sizeof(true_command), &fd);
    int retried = pid > 0 && fd >= 0 && open_eintr_remaining == 0 && child_open_calls == 3;
    if (!retried) {
        cleanup(pid, &fd);
        return failure(name, "pidfd_open did not retry EINTR");
    }
    int32_t status = rt_child_wait(pid, 0);
    rt_child_release(fd);
    if (status != 1)
        return failure(name, "open-retry fixture did not exit successfully");

    clear_faults();
    pid = rt_child_spawn(sleep_command, sizeof(sleep_command), &fd);
    if (pid <= 0 || fd < 0) {
        cleanup(pid, &fd);
        return failure(name, "signal-retry fixture did not spawn");
    }
    signal_eintr_remaining = 2;
    int32_t stopped = rt_child_stop(pid, &fd, 0);
    retried = stopped == 0 && signal_eintr_remaining == 0 && send_calls == 3;
    status = rt_child_wait(pid, 0);
    rt_child_release(fd);
    if (!retried || status != 256 + SIGTERM)
        return failure(name, "pidfd_send_signal did not retry EINTR and reap");
    puts("PASS interrupted_pidfd_syscalls");
    return 0;
}

int main(void)
{
    int failures = 0;
    clear_faults();
    failures += sigchld_rejection();
    failures += post_spawn_recovery();
    failures += fd_count_repeated();
    failures += interrupted_pidfd_calls();
    printf("Focused child-process regressions: %d/4 groups passed\n", 4 - failures);
    return failures != 0;
}
