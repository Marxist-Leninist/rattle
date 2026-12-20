// SPDX-License-Identifier: Apache-2.0
#define _GNU_SOURCE
#include <errno.h>
#include <signal.h>
#include <spawn.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>

/* A pidfd acquired after spawn relies on this child remaining waitable.
 * Check the policy without changing process-wide signal handling. The caller
 * must still be the child's sole reaper; another waitpid caller is not safe. */
static int child_reaping_policy(void) {
    struct sigaction action;
    if (sigaction(SIGCHLD, NULL, &action) < 0) return errno;
    if (action.sa_handler != SIG_DFL || (action.sa_flags & SA_NOCLDWAIT))
        return ENOTSUP;
    return 0;
}

/* A negative result carries errno, leaving ordinary wait usable. */
static int child_pidfd_open(pid_t pid) {
    long fd;
    do {
        fd = syscall(SYS_pidfd_open, pid, 0);
    } while (fd < 0 && errno == EINTR);
    return fd < 0 ? -errno : (int)fd;
}

/* The byte slice is borrowed for this call. Each string includes its NUL.
 * The parent and child share neither heap pointers nor an environment. */
int32_t rt_child_spawn(const uint8_t *data, size_t len, int32_t *pidfd) {
    *pidfd = -1;
    if (len < 2 || data[0] != '/' || data[len-1] != 0) return -EINVAL;
    int policy = child_reaping_policy();
    if (policy) return -policy;
    size_t n = 0;
    for (size_t i = 0; i < len; i++) {
        if (!data[i] && ++n > 4096) return -E2BIG;
    }
    char **argv = calloc(n + 1, sizeof(*argv));
    if (!argv) return -ENOMEM;
    argv[0] = (char *)data;
    for (size_t i = 0, j = 1; i < len - 1; i++) {
        if (data[i] == 0) argv[j++] = (char *)(data + i + 1);
    }
    char *envp[] = { NULL };
    posix_spawn_file_actions_t actions;
    posix_spawnattr_t attr;
    pid_t pid = -1;
    int rc = posix_spawn_file_actions_init(&actions);
    if (rc) goto out;
    rc = posix_spawn_file_actions_addclosefrom_np(&actions, 3);
    if (rc) goto destroy_actions;
    rc = posix_spawnattr_init(&attr);
    if (rc) goto destroy_actions;

    sigset_t unblocked, defaults;
    sigemptyset(&unblocked);
    sigemptyset(&defaults);
    sigaddset(&defaults, SIGPIPE);
    sigaddset(&defaults, SIGINT);
    sigaddset(&defaults, SIGTERM);
    rc = posix_spawnattr_setsigmask(&attr, &unblocked);
    if (!rc) rc = posix_spawnattr_setsigdefault(&attr, &defaults);
    if (!rc) rc = posix_spawnattr_setflags(&attr, POSIX_SPAWN_SETSIGMASK | POSIX_SPAWN_SETSIGDEF);
    if (!rc) rc = posix_spawn(&pid, argv[0], &actions, &attr, argv, envp);
    if (!rc) {
        /* Preserve ownership even if obtaining a pidfd fails. Waiting remains
         * usable; cancellation can retry acquisition after a transient failure. */
        *pidfd = child_pidfd_open(pid);
    }
    posix_spawnattr_destroy(&attr);
destroy_actions:
    posix_spawn_file_actions_destroy(&actions);
out:
    free(argv);
    return rc ? -rc : pid;
}

/* <0: negative errno, 0: running, 1..256: exited, 257+: signalled. */
int32_t rt_child_wait(int32_t pid, int32_t poll) {
    if (pid <= 0) return -EINVAL;
    for (;;) {
        int status;
        pid_t r = waitpid(pid, &status, poll ? WNOHANG : 0);
        if (r == 0) return 0;
        if (r < 0) {
            if (errno == EINTR) continue;
            return -errno;
        }
        if (WIFEXITED(status)) return 1 + WEXITSTATUS(status);
        if (WIFSIGNALED(status)) return 256 + WTERMSIG(status);
    }
}

int32_t rt_child_stop(int32_t pid, int32_t *pidfd, int32_t force) {
    if (pid <= 0 || pidfd == NULL) return EINVAL;
    if (*pidfd < 0) {
        int policy = child_reaping_policy();
        if (policy) return policy;
        *pidfd = child_pidfd_open(pid);
        if (*pidfd < 0) return -*pidfd;
    }
    /* Confirm the handle refers to a child before using it. */
    siginfo_t info = {0};
    int r;
    do {
        r = waitid(P_PIDFD, (id_t)*pidfd, &info, WEXITED | WNOHANG | WNOWAIT);
    } while (r < 0 && errno == EINTR);
    if (r < 0) return errno;
    if (info.si_pid) return 0;
    do {
        r = (int)syscall(SYS_pidfd_send_signal, *pidfd,
                         force ? SIGKILL : SIGTERM, NULL, 0);
    } while (r < 0 && errno == EINTR);
    return r < 0 && errno != ESRCH ? errno : 0;
}

void rt_child_release(int32_t fd) {
    if (fd >= 0) (void)close(fd);
}
