// SPDX-License-Identifier: Apache-2.0
#define _POSIX_C_SOURCE 200809L
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

int main(int argc, char **argv) {
    if (argc < 2) return 80;
    if (!strcmp(argv[1], "literal")) {
        if (argc != 6 || strcmp(argv[2], "two words") || *argv[3] ||
            strcmp(argv[4], "$HOME * ; echo") || strcmp(argv[5], "abc=123")) return 81;
        return 0;
    }
    if (!strcmp(argv[1], "isolation")) {
        if (getenv("PARENT_ONLY") != NULL) return 82;
        if (fcntl(9, F_GETFD) >= 0 || errno != EBADF) return 83;
        sigset_t mask;
        struct sigaction action;
        if (sigprocmask(SIG_SETMASK, NULL, &mask) ||
            sigismember(&mask,SIGTERM) || sigismember(&mask,SIGINT)) return 84;
        if (sigaction(SIGPIPE, NULL, &action) || action.sa_handler != SIG_DFL) return 85;
        return 0;
    }
    if (!strcmp(argv[1], "wait")) {
        alarm(5);
        for (;;) pause();
    }
    if (!strcmp(argv[1], "last")) return 255;
    if (!strcmp(argv[1], "signal")) raise(SIGTERM);
    return 86;
}
