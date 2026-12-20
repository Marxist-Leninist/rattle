#define _GNU_SOURCE
#include <assert.h>
#include <errno.h>
#include <signal.h>
#include <stdint.h>
#include <stdlib.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>
static int ew, ei, es, status_value, waits, ids, syscalls, closes;
static pid_t fake_waitpid(pid_t p, int *s, int flags) {
    (void)flags; ++waits; if(ew){errno=ew;return -1;}*s=status_value;return p;
}
static int fake_waitid(idtype_t type, id_t id, siginfo_t *info, int flags) {
    (void)type;(void)id;(void)flags;++ids;if(ei){errno=ei;return -1;}info->si_pid=0;return 0;
}
static long fake_syscall(long n, ...) {
    ++syscalls;if(es){errno=es;return -1;}return n==SYS_pidfd_open?42:0;
}
static int fake_close(int fd) { assert(fd==42);++closes;errno=EINTR;return -1; }
#define waitpid fake_waitpid
#define waitid fake_waitid
#define syscall fake_syscall
#define close fake_close
#include "linux.c"
#undef waitpid
#undef waitid
#undef syscall
#undef close
static void reset(void) { ew=ei=es=status_value=waits=ids=syscalls=closes=0; }
int main(void) {
    reset();assert(rt_child_wait(0,0)==-EINVAL && waits==0);
    reset();ew=EINTR;assert(rt_child_wait(123,0)==-EINTR && waits==1);
    reset();status_value=(SIGSTOP<<8)|0x7f;assert(rt_child_wait(123,0)==-4096 && waits==1);
    reset();assert(rt_child_wait(123,0)==1 && waits==1);
    reset();ew=ECHILD;assert(rt_child_wait(123,1)==-ECHILD && waits==1);
    reset();es=EINTR;assert(child_pidfd_open(123)==-EINTR && syscalls==1);
    int32_t fd;
    reset();es=EINTR;fd=-1;assert(rt_child_stop(123,&fd,0)==EINTR && fd==-EINTR && syscalls==1 && ids==0);
    reset();ei=EINTR;fd=42;assert(rt_child_stop(123,&fd,0)==EINTR && ids==1 && syscalls==0);
    reset();es=EINTR;fd=42;assert(rt_child_stop(123,&fd,1)==EINTR && ids==1 && syscalls==1);
    reset();ei=ECHILD;fd=42;assert(rt_child_stop(123,&fd,0)==ECHILD && ids==1 && syscalls==0);
    reset();es=ESRCH;fd=42;assert(rt_child_stop(123,&fd,0)==0 && ids==1 && syscalls==1);
    reset();rt_child_release(42);rt_child_release(-1);assert(closes==1);
    return 0;
}
