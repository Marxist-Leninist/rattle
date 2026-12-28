// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0
// Keeps the guest's timers as timers of the runner.
#define _GNU_SOURCE
#include "timers.h"
#include "confine.h"
#include <errno.h>
#include <stdlib.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

// Only live timers are stored, so memory and execve cleanup follow the active count
// rather than the monotonically increasing ids Linux assigns.
static struct timer {
  unsigned id;
  int signal, thread, overrun;
} *timers;
static size_t live, cap;
static int withdrawn = -1;

static struct timer *find_timer(unsigned id) {
  for (size_t i = 0; i < live; i++)
    if (timers[i].id == id) return &timers[i];
  return NULL;
}

static void remove_timer(unsigned id) {
  for (size_t i = 0; i < live; i++) {
    if (timers[i].id != id) continue;
    timers[i] = timers[--live];
    if (cap > 16 && live <= cap / 4) {
      size_t smaller = cap / 2;
      struct timer *shrunk = realloc(timers, smaller * sizeof *timers);
      if (shrunk != NULL) timers = shrunk, cap = smaller;
    }
    return;
  }
}

// Every timer sends the runner a signal that is harmless to it.
static long create(int clock, const struct sigevent *given, int *answer) {
  struct timer asked = {0, SIGALRM, 0, 0};
  struct sigevent event = given ? *given : (struct sigevent){0};
  unsigned id;
  if (answer == NULL) return -EFAULT;
  if (clock == CLOCK_REALTIME_ALARM || clock == CLOCK_BOOTTIME_ALARM) return -EPERM;
  if (event.sigev_signo > 0 && event.sigev_signo <= 64) {
    asked.signal = event.sigev_signo;
    if (event.sigev_notify == SIGEV_THREAD_ID) asked.thread = event._sigev_un._tid;
    if (asked.thread > 0) event.sigev_notify = SIGEV_SIGNAL;
    event.sigev_signo = SIGSTKFLT;
  }
  if (clock < 0) clock |= ~7;  // it names a process or thread, taken to be the caller
  if (syscall(SYS_timer_create, clock, given ? &event : NULL, &id) != 0) return -errno;
  asked.id = id;
  struct timer *existing = find_timer(id);
  if (existing != NULL) {
    *existing = asked;
  } else {
    if (live == cap) {
      size_t bigger = cap ? cap * 2 : 16;
      struct timer *grown = realloc(timers, bigger * sizeof *timers);
      must(grown != NULL, "realloc");
      timers = grown;
      cap = bigger;
    }
    timers[live++] = asked;
  }
  *answer = (int)id;
  return 0;
}

int keep_time(long number, const long *a, long *result) {
  switch (number) {
  case BECOME:
    for (size_t i = 0; i < live; i++) syscall(SYS_timer_delete, timers[i].id);
    forget_timers();
    return 0;
  case SYS_timer_create:
    *result = create(a[0], (struct sigevent *)a[1], (int *)a[2]);
    return 1;
  case SYS_timer_getoverrun:
    if (perform(number, a) < 0) {
      *result = -EINVAL;
    } else {
      struct timer *t = find_timer((unsigned)a[0]);
      *result = t != NULL ? t->overrun : 0;
    }
    return 1;
  case SYS_timer_settime:
    if ((*result = perform(number, a)) == 0) {
      withdrawn = (int)a[0];
      struct timer *t = find_timer((unsigned)a[0]);
      if (t != NULL) t->overrun = 0;
    }
    return 1;
  case SYS_timer_delete:
    if ((*result = perform(number, a)) == 0) {
      withdrawn = (int)a[0];
      remove_timer((unsigned)a[0]);
    }
    return 1;
  case SYS_timer_gettime:
  case SYS_alarm:
  case SYS_getitimer:
  case SYS_setitimer:
    *result = perform(number, a);
    return 1;
  default: return 0;
  }
}

int describe_timer(siginfo_t *found) {
  struct timer *t = find_timer((unsigned)found->si_timerid);
  if (t == NULL) return 0;
  found->si_signo = t->signal;
  ((long *)found)[15] = t->thread;
  return 1;  // not for the next program
}

int withdrawn_timer(siginfo_t *found) {
  if (withdrawn < 0) return 0;
  *found = (siginfo_t){.si_code = SI_TIMER};
  found->si_timerid = withdrawn;
  withdrawn = -1;
  return 1;
}

void forget_timers(void) {
  free(timers);
  timers = NULL;
  live = cap = 0;
  withdrawn = -1;
}

void note_overrun(unsigned timer, int overrun) {
  struct timer *t = find_timer(timer);
  if (t != NULL) t->overrun = overrun;
}
