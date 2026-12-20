// SPDX-License-Identifier: Apache-2.0
// Linux userspace probes. Only this process's own threads receive signals.
#define _GNU_SOURCE
#include <errno.h>
#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/poll.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#define NEED(test) do { if (!(test)) { fprintf(stderr, "failed line %d: %s\n", __LINE__, #test); _Exit(1); } } while (0)
enum { ROUNDS = 4096, SIGNALS = 64 };
static pthread_barrier_t barrier;
static _Atomic int state, pending, turn;
static int seen[2];
static const int ranks[6][4] = {
    {0,1,2,3}, {0,1,3,2}, {0,2,3,1}, {1,0,2,3}, {1,0,3,2}, {2,0,1,3}
};

static void sync_pair(void) {
    int rc = pthread_barrier_wait(&barrier);
    NEED(rc == 0 || rc == PTHREAD_BARRIER_SERIAL_THREAD);
}

static void await_turn(int k) {
    while (atomic_load(&turn) != k) sched_yield();
}

static void *publish(void *which) {
    int lane = *(const int *)which;
    _Atomic int *mine = lane ? &pending : &state;
    _Atomic int *other = lane ? &state : &pending;
    for (int i = 0; i < 6 + ROUNDS + 1; ++i) {
        if (!lane) {
            atomic_store(&state, 0);
            atomic_store(&pending, 0);
            atomic_store(&turn, 0);
        }
        sync_pair();
        if (i < 6) {
            await_turn(ranks[i][lane]);
            atomic_store(mine, 1);
            atomic_fetch_add(&turn, 1);
            await_turn(ranks[i][3-lane]);
            seen[lane] = atomic_load(other);
            atomic_fetch_add(&turn, 1);
        } else if (i < 6 + ROUNDS) {
            atomic_store(mine, 1);
            seen[lane] = atomic_load(other);
        } else {
            // Deliberate bad protocol. Require both early reads before either publication.
            seen[lane] = atomic_load(other);
            sync_pair();
            atomic_store(mine, 1);
        }
        sync_pair();
        if (!lane) {
            if (i < 6) {
                NEED(seen[0] == (ranks[i][1] < ranks[i][3]));
                NEED(seen[1] == (ranks[i][0] < ranks[i][2]));
                printf("%s%d", i ? "," : "", seen[0] ? 1 : 2);
            } else if (i < 6 + ROUNDS) {
                ++((int *)which)[1 + seen[0] + 2*seen[1]];
            } else {
                NEED(!seen[0] && !seen[1]);
            }
        }
    }
    return NULL;
}

static _Atomic int ready, go, tid;
_Static_assert(ATOMIC_INT_LOCK_FREE == 2, "SIGUSR1 probe requires lock-free int");
static _Atomic int handled;
static sigset_t unblocked;

static void notify(int signo) {
    (void)signo;
    ++handled;
}

static int pending_here(void) {
    sigset_t mask;
    NEED(sigpending(&mask) == 0);
    return sigismember(&mask, SIGUSR1);
}

static void *sleeping_thread(void *unused) {
    (void)unused;
    atomic_store(&tid, (int)syscall(SYS_gettid));
    for (int i = 1; i <= 3 * SIGNALS; ++i) {
        NEED(!pending_here());
        handled = 0;
        atomic_store(&ready, i);
        if (i <= SIGNALS) {
            while (atomic_load(&go) != i) sched_yield();
            NEED(pending_here() == 1 && !handled);
        }
        // Swap the mask atomically on entry. Unexpected wakeups and timeouts fail.
        struct timespec limit = { .tv_sec = 2 };
        int rc = ppoll(NULL, 0, &limit, &unblocked);
        NEED(rc == -1 && errno == EINTR && handled == 1);
        NEED(!pending_here());
        sigset_t restored;
        NEED(pthread_sigmask(SIG_SETMASK, NULL, &restored) == 0);
        NEED(sigismember(&restored, SIGUSR1) == 1);
    }
    return NULL;
}

static bool sleeping_unblocked(int thread_id) {
    char path[100], line[256];
    snprintf(path, sizeof(path), "/proc/self/task/%d/status", thread_id);
    FILE *in = fopen(path, "r");
    NEED(in != NULL);
    char state_letter = '?';
    unsigned long long mask = ~0ULL;
    while (fgets(line, sizeof(line), in)) {
        if (!strncmp(line, "State:", 6)) NEED(sscanf(line,"State: %c",&state_letter) == 1);
        if (!strncmp(line, "SigBlk:", 7)) NEED(sscanf(line,"SigBlk: %llx",&mask) == 1);
    }
    NEED(fclose(in) == 0);
    return state_letter == 'S' && !(mask & (1ULL << (SIGUSR1-1)));
}

int main(void) {
    alarm(20);
    setbuf(stdout, NULL);
    NEED(pthread_barrier_init(&barrier, NULL, 2) == 0);
    printf("{\"ordered\":[");
    int lanes[2][5] = {{0},{1}};
    pthread_t jobs[2];
    for (int i = 0; i < 2; ++i) NEED(!pthread_create(&jobs[i], NULL, publish, lanes[i]));
    for (int i = 0; i < 2; ++i) NEED(!pthread_join(jobs[i], NULL));
    NEED(!pthread_barrier_destroy(&barrier));
    NEED(!lanes[0][1]);
    printf("],\"early_read_control_neither\":true,\"races\":%d,\"neither\":%d,\"sleeper_only\":%d,\"waker_only\":%d,\"both\":%d,",
           ROUNDS, lanes[0][1], lanes[0][2], lanes[0][3], lanes[0][4]);
    struct sigaction action = {0};
    action.sa_handler = notify;
    NEED(sigemptyset(&action.sa_mask) == 0 && sigaction(SIGUSR1, &action, NULL) == 0);
    sigset_t block;
    NEED(sigemptyset(&block) == 0 && sigaddset(&block, SIGUSR1) == 0);
    NEED(!pthread_sigmask(SIG_BLOCK, &block, &unblocked));
    NEED(!sigdelset(&unblocked, SIGUSR1));
    pthread_t worker;
    NEED(!pthread_create(&worker, NULL, sleeping_thread, NULL));
    for (int i = 1; i <= 3 * SIGNALS; ++i) {
        while (atomic_load(&ready) != i) sched_yield();
        if (i > SIGNALS && i <= 2*SIGNALS) {
            while (!sleeping_unblocked(atomic_load(&tid))) sched_yield();
        }
        NEED(!pthread_kill(worker, SIGUSR1));
        if (i <= SIGNALS) atomic_store(&go, i);
    }
    NEED(!pthread_join(worker, NULL));
    printf("\"pending_before_ppoll\":%d,\"sleep_observed_before_signal\":%d,\"racing_ppoll\":%d}\n",
           SIGNALS, SIGNALS, SIGNALS);
    return 0;
}
