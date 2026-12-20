// SPDX-License-Identifier: Apache-2.0
// Actual command invoked by the monitor. Keep signal-handler work async-safe.
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static void notify(int sig) {
    (void)sig;
    const char data[] = "term\n";
    if (write(STDOUT_FILENO, data, sizeof(data) - 1) < 0) _exit(90);
}

static void finish(int sig) {
    notify(sig);
    _exit(0);
}

int main(int argc, char **argv, char **envp) {
    if (argc < 2) return 80;
    if (!strcmp(argv[1], "return")) return argc == 3 ? atoi(argv[2]) : 81;
    if (!strcmp(argv[1], "signal")) {
        raise(SIGTERM);
        return 82;
    }
    if (!strcmp(argv[1], "probe")) {
        if (argc != 3) return 83;
        if (envp[0]) return 84;
        int fd = atoi(argv[2]);
        errno = 0;
        if (fd < 3 || fcntl(fd, F_GETFD) != -1 || errno != EBADF) return 85;
        sigset_t mask;
        if (sigprocmask(SIG_BLOCK, NULL, &mask)) return 86;
        const int signals[] = { SIGPIPE, SIGINT, SIGTERM };
        for (unsigned i = 0; i < 3; ++i) {
            struct sigaction sa;
            if (sigaction(signals[i], NULL, &sa) || sa.sa_handler != SIG_DFL ||
                sigismember(&mask, signals[i]) != 0) return 87;
        }
        puts("isolated");
        return 0;
    }
    if (!strcmp(argv[1], "args")) {
        for (int i = 2; i < argc; ++i)
            if (fwrite(argv[i], 1, strlen(argv[i]) + 1, stdout) != strlen(argv[i]) + 1)
                return 88;
        return 0;
    }
    if (!strcmp(argv[1], "count")) {
        printf("%d\n", argc);
        return 0;
    }
    if (!strcmp(argv[1], "graceful") || !strcmp(argv[1], "stubborn")) {
        struct sigaction action = {0};
        action.sa_handler = !strcmp(argv[1], "graceful") ? finish : notify;
        if (sigemptyset(&action.sa_mask) || sigaction(SIGTERM, &action, NULL)) return 89;
        printf("pid=%ld\n", (long)getpid());
        fflush(stdout);
        alarm(6); // Bound the fixture if the monitor itself fails.
        for (;;) pause();
    }
    return 91;
}
