// SPDX-License-Identifier: Apache-2.0
// timers.c tracks only live timers, so repeated create/delete cycles do not grow the table
// and BECOME deletes only timers that are still active. Built with timers.c directly.
// Run by .github/workflows/x86-run.yml on x86-64 Linux.
#define _GNU_SOURCE
#include "../timers.h"
#include "../confine.h"
#include <stdio.h>
#include <stdlib.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

long perform(long number, const long *a) {
  long r = syscall(number, a[0], a[1], a[2], a[3], a[4], a[5]);
  return r < 0 ? -1 : r;
}

void must(int ok, const char *what) {
  if (!ok) perror(what), exit(2);
}

static void check(int ok, const char *what) {
  if (!ok) {
    fprintf(stderr, "FAIL: %s\n", what);
    exit(1);
  }
}

static int make_timer(int sig) {
  int id = -1;
  struct sigevent ev = {.sigev_notify = SIGEV_SIGNAL, .sigev_signo = sig};
  long result = 0, args[6] = {CLOCK_MONOTONIC, (long)&ev, (long)&id};
  check(keep_time(SYS_timer_create, args, &result) && result == 0, "timer_create");
  return id;
}

static void drop_timer(int id) {
  long result = 0, args[6] = {id};
  check(keep_time(SYS_timer_delete, args, &result) && result == 0, "timer_delete");
}

int main(void) {
  // 1. Deleted timers are removed from active tracking.
  int a = make_timer(SIGUSR1);
  int b = make_timer(SIGUSR2);
  int c = make_timer(SIGALRM);
  drop_timer(b);
  siginfo_t info;
  info.si_timerid = a;
  check(describe_timer(&info) && info.si_signo == SIGUSR1, "timer a still active");
  info.si_timerid = b;
  check(!describe_timer(&info), "deleted timer b removed");
  info.si_timerid = c;
  check(describe_timer(&info) && info.si_signo == SIGALRM, "timer c still active");
  note_overrun((unsigned)b, 42);
  note_overrun((unsigned)a, 7);
  long over = 0, over_args[6] = {a};
  check(keep_time(SYS_timer_getoverrun, over_args, &over) && over == 7, "timer a overrun kept");
  drop_timer(a);
  drop_timer(c);

  // 2. Repeated create/delete cycles with 0-1 live timers at a time.
  const int cycles = 50000;
  for (int i = 0; i < cycles; i++) {
    int id = make_timer(SIGUSR1);
    drop_timer(id);
  }
  long become_res = 0, none[6] = {0};
  keep_time(BECOME, none, &become_res);
  check(!withdrawn_timer(&info), "BECOME clears withdrawn timer");

  // 3. Active timers during BECOME are deleted and forgotten.
  enum { BATCH = 64 };
  int batch[BATCH];
  for (int i = 0; i < BATCH; i++) batch[i] = make_timer(SIGUSR2);
  for (int i = 0; i < BATCH; i += 2) drop_timer(batch[i]);
  for (int i = 1; i < BATCH; i += 2) {
    info.si_timerid = batch[i];
    check(describe_timer(&info) && info.si_signo == SIGUSR2, "odd timer active before BECOME");
  }
  keep_time(BECOME, none, &become_res);
  for (int i = 0; i < BATCH; i++) {
    info.si_timerid = batch[i];
    check(!describe_timer(&info), "timer removed after BECOME");
  }
  check(!withdrawn_timer(&info), "BECOME clears withdrawn timer after batch");

  puts("ok: timers.c tracks only live timers");
  return 0;
}
