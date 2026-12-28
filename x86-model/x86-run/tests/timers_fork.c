// SPDX-License-Identifier: Apache-2.0
// A forked runner keeps none of the guest's timers (#136): Linux fork() keeps no POSIX timers,
// so after forget_timers() the child neither hears the parent's withdrawal nor maps its timers.
// Built with timers.c alone; perform and must stand in for confine.c. Run by
// .github/workflows/x86-run.yml on x86-64 Linux.
#define _GNU_SOURCE
#include "../timers.h"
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

int main(void) {
  int id;
  long result, made[6] = {CLOCK_MONOTONIC, 0, (long)&id};
  if (!keep_time(SYS_timer_create, made, &result) || result != 0) return puts("timer_create failed"), 2;
  long gone[6] = {id};
  if (!keep_time(SYS_timer_delete, gone, &result) || result != 0) return puts("timer_delete failed"), 2;
  forget_timers();
  siginfo_t found;
  if (withdrawn_timer(&found)) return puts("FAIL: the parent's withdrawal reached the child"), 1;
  found.si_timerid = id;
  if (describe_timer(&found)) return puts("FAIL: the child kept the parent's timer"), 1;
  puts("ok: a forked runner starts with no timers");
  return 0;
}
