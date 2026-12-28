// SPDX-License-Identifier: Apache-2.0
// Zero-length socket addresses name no peer on Linux, so without --net both sendto and sendmsg
// must allow them while still refusing non-zero addresses and non-SOL_SOCKET control messages.
// Run by .github/workflows/x86-run.yml on x86-64 Linux.
#define _GNU_SOURCE
#include "../confine.h"
#include <errno.h>
#include <netinet/in.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/syscall.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <unistd.h>

static int failures;

static void check(int ok, const char *what, long got) {
  if (!ok) {
    fprintf(stderr, "FAIL: %s (got %ld)\n", what, got);
    failures++;
  }
}

static void run_offline(void) {
  int sv[2];
  if (socketpair(AF_UNIX, SOCK_DGRAM, 0, sv) != 0) perror("socketpair"), _exit(2);
  struct sockaddr_un addr = {.sun_family = AF_UNIX};
  struct iovec iov = {.iov_base = (void *)"m", .iov_len = 1};
  char cbuf[CMSG_SPACE(sizeof(int))];
  memset(cbuf, 0, sizeof(cbuf));

  confine("", "/bin/true", 8L << 20, /*net=*/0, 4);

  long r;
  r = answer(SYS_sendto, (long[6]){sv[0], (long)"t", 1, 0, 0, 0});
  check(r == 1, "offline sendto(NULL, 0) allowed", r);

  r = answer(SYS_sendto, (long[6]){sv[0], (long)"t", 1, 0, (long)&addr, 0});
  check(r == 1, "offline sendto(addr, 0) allowed", r);

  r = answer(SYS_sendto, (long[6]){sv[0], (long)"t", 1, 0, 0, sizeof(addr)});
  check(r == 1, "offline sendto(NULL, sizeof) allowed", r);

  r = answer(SYS_sendto, (long[6]){sv[0], (long)"t", 1, 0, (long)&addr, (long)(1ULL << 32)});
  check(r == 1, "offline sendto(addr, high bits only) allowed", r);

  r = answer(SYS_sendto, (long[6]){sv[0], (long)"t", 1, 0, (long)&addr, sizeof(addr)});
  check(r == -EACCES, "offline sendto(addr, sizeof) denied", r);

  struct msghdr m = {.msg_name = NULL, .msg_namelen = 0, .msg_iov = &iov, .msg_iovlen = 1};
  r = answer(SYS_sendmsg, (long[6]){sv[0], (long)&m, 0});
  check(r == 1, "offline sendmsg(NULL, 0) allowed", r);

  m.msg_name = &addr;
  m.msg_namelen = 0;
  r = answer(SYS_sendmsg, (long[6]){sv[0], (long)&m, 0});
  check(r == 1, "offline sendmsg(addr, 0) allowed", r);

  m.msg_name = &addr;
  m.msg_namelen = sizeof(addr);
  r = answer(SYS_sendmsg, (long[6]){sv[0], (long)&m, 0});
  check(r == -EACCES, "offline sendmsg(addr, sizeof) denied", r);

  m.msg_name = &addr;
  m.msg_namelen = 0;
  m.msg_control = cbuf;
  m.msg_controllen = sizeof(cbuf);
  struct cmsghdr *cm = CMSG_FIRSTHDR(&m);
  cm->cmsg_level = IPPROTO_IP;
  cm->cmsg_type = 0;
  cm->cmsg_len = CMSG_LEN(sizeof(int));
  r = answer(SYS_sendmsg, (long[6]){sv[0], (long)&m, 0});
  check(r == -EACCES, "offline sendmsg(addr, 0, non-SOL_SOCKET cmsg) denied", r);

  close(sv[0]);
  close(sv[1]);
  _exit(failures != 0);
}

static void run_online(void) {
  int sv[2];
  if (socketpair(AF_UNIX, SOCK_DGRAM, 0, sv) != 0) perror("socketpair"), _exit(2);
  struct sockaddr_un addr = {.sun_family = AF_UNIX};
  struct iovec iov = {.iov_base = (void *)"m", .iov_len = 1};

  confine("", "/bin/true", 8L << 20, /*net=*/1, 4);

  long r;
  r = answer(SYS_sendto, (long[6]){sv[0], (long)"t", 1, 0, (long)&addr, 0});
  check(r == 1, "online sendto(addr, 0) allowed", r);

  r = answer(SYS_sendto, (long[6]){sv[0], (long)"t", 1, 0, (long)&addr, sizeof(addr)});
  check(r != -EACCES, "online sendto(addr, sizeof) not denied by confine", r);

  struct msghdr m = {.msg_name = &addr, .msg_namelen = 0, .msg_iov = &iov, .msg_iovlen = 1};
  r = answer(SYS_sendmsg, (long[6]){sv[0], (long)&m, 0});
  check(r == 1, "online sendmsg(addr, 0) allowed", r);

  m.msg_namelen = sizeof(addr);
  r = answer(SYS_sendmsg, (long[6]){sv[0], (long)&m, 0});
  check(r != -EACCES, "online sendmsg(addr, sizeof) not denied by confine", r);

  close(sv[0]);
  close(sv[1]);
  _exit(failures != 0);
}

static int run_child(void (*fn)(void), const char *name) {
  pid_t pid = fork();
  if (pid < 0) perror("fork"), exit(2);
  if (pid == 0) fn();
  int status = 0;
  if (waitpid(pid, &status, 0) != pid) perror("waitpid"), exit(2);
  if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
    fprintf(stderr, "FAIL: child %s exited with status %d\n", name, status);
    return 1;
  }
  return 0;
}

int main(void) {
  int bad = 0;
  bad |= run_child(run_offline, "offline");
  bad |= run_child(run_online, "online");
  if (bad) return 1;
  puts("ok: zero-length socket addresses handled correctly");
  return 0;
}
