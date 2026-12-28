// SPDX-License-Identifier: Apache-2.0
// Regression and stress test for concurrent accesses to confine.c's shared
// noted[2] (via limits) and persona (via impersonate), including fork() while
// sibling threads hammer both (#136).
// Includes ../confine.c directly so static helpers can be tested without
// Landlock setup. Run by .github/workflows/x86-run.yml on x86-64 Linux.
#include "../confine.c"

enum { THREADS = 4, ITERS = 50000, FORKS = 20 };

static _Atomic int stop_workers;

static void *limit_worker(void *arg) {
  long id = (long)arg;
  for (int i = 0; i < ITERS && !atomic_load_explicit(&stop_workers, memory_order_relaxed); i++) {
    rlim_t val = (rlim_t)(100 + ((i + id * 13) % 900));
    struct rlimit next = {val, 1000};
    struct rlimit prev = {0, 0};
    int res = (i & 1) ? RLIMIT_AS : RLIMIT_DATA;
    long r = limits(0, res, &next, &prev);
    if (r != 0) {
      fprintf(stderr, "FAIL: limits returned %ld\n", r);
      _exit(1);
    }
    if (prev.rlim_max != 1000 || prev.rlim_cur < 100 || prev.rlim_cur >= 1000) {
      fprintf(stderr, "FAIL: torn rlimit {%llu, %llu}\n",
              (unsigned long long)prev.rlim_cur, (unsigned long long)prev.rlim_max);
      _exit(1);
    }
  }
  return NULL;
}

static void *persona_worker(void *arg) {
  long id = (long)arg;
  for (int i = 0; i < ITERS && !atomic_load_explicit(&stop_workers, memory_order_relaxed); i++) {
    unsigned want = (unsigned)((i + id * 17) % 16);
    long old = impersonate(want);
    if (old < 0 || old >= 16) {
      fprintf(stderr, "FAIL: unexpected persona %ld\n", old);
      _exit(1);
    }
    long cur = impersonate(~0u);
    if (cur < 0 || cur >= 16) {
      fprintf(stderr, "FAIL: unexpected queried persona %ld\n", cur);
      _exit(1);
    }
  }
  return NULL;
}

int main(void) {
  noted[0] = (struct rlimit){100, 1000};
  noted[1] = (struct rlimit){100, 1000};
  atomic_store_explicit(&persona, 0, memory_order_relaxed);
  if (pthread_atfork(limits_lock_acquire, limits_lock_release, limits_lock_release) != 0) {
    perror("pthread_atfork");
    return 2;
  }

  pthread_t limit_threads[THREADS], persona_threads[THREADS];
  for (long i = 0; i < THREADS; i++) {
    if (pthread_create(&limit_threads[i], NULL, limit_worker, (void *)i) != 0) return 2;
    if (pthread_create(&persona_threads[i], NULL, persona_worker, (void *)i) != 0) return 2;
  }

  // Exercise fork() while sibling threads contend on limits_lock and persona.
  for (int f = 0; f < FORKS; f++) {
    pid_t pid = fork();
    if (pid < 0) {
      perror("fork");
      return 2;
    }
    if (pid == 0) {
      struct rlimit cur = {0, 0};
      if (limits(0, RLIMIT_AS, NULL, &cur) != 0) _exit(1);
      if (cur.rlim_max != 1000 || cur.rlim_cur < 100 || cur.rlim_cur >= 1000) _exit(1);
      long p = impersonate(~0u);
      if (p < 0 || p >= 16) _exit(1);
      _exit(0);
    }
    int status = 0;
    while (waitpid(pid, &status, 0) < 0 && errno == EINTR) continue;
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
      fprintf(stderr, "FAIL: forked child failed with status %d\n", status);
      atomic_store_explicit(&stop_workers, 1, memory_order_relaxed);
      return 1;
    }
  }

  for (int i = 0; i < THREADS; i++) {
    pthread_join(limit_threads[i], NULL);
    pthread_join(persona_threads[i], NULL);
  }

  puts("ok: confine noted[] and persona are race-free under threads and fork");
  return 0;
}
