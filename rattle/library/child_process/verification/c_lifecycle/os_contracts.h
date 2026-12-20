// SPDX-License-Identifier: Apache-2.0
#ifndef CHILD_PROCESS_LIFECYCLE_OS_CONTRACTS_H
#define CHILD_PROCESS_LIFECYCLE_OS_CONTRACTS_H
#include <stdint.h>
#include <stddef.h>
#include <limits.h>
#include "linux_constants.h"

/* Proof-only declarations of the Linux/libc boundary. See TRUSTED_CONTRACTS.md.
 * Function bodies come directly from production linux.c. These declarations
 * are assumptions, not implementations or proofs of Linux. */
typedef int pid_t;
typedef unsigned int id_t;
struct sigaction { void (*sa_handler)(int); int sa_flags; };
typedef struct { pid_t si_pid; } siginfo_t;
#define SIG_DFL ((void (*)(int))0)

extern int os_errno;
#define errno os_errno
extern long obs_open_result;
extern int obs_open_errno;
extern int obs_wait_seen, obs_wait_result, obs_wait_fd;
extern int obs_confirmed, obs_live;
extern int obs_send_seen, obs_send_result, obs_send_errno;
extern int obs_send_fd, obs_send_signal;
extern int obs_close_calls, obs_close_fd;
extern int obs_waitpid_seen, obs_waitpid_result, obs_waitpid_errno;
extern int obs_waitpid_status;

/*@ requires sig == SIGCHLD;
    requires new_action == \null;
    requires \valid(old_action);
    assigns *old_action, os_errno;
    ensures \result == 0 || \result == -1;
    ensures \result == -1 ==> 1 <= os_errno <= 4095;
*/
int sigaction(int sig, const struct sigaction *new_action,
              struct sigaction *old_action);

/*@ requires pid > 0;
    requires flags == 0;
    assigns os_errno, obs_open_result, obs_open_errno;
    ensures \result == -1 || 0 <= \result <= INT_MAX;
    ensures \result == -1 ==> 1 <= os_errno <= 4095;
    ensures obs_open_result == \result;
    ensures obs_open_errno == (\result == -1 ? os_errno : 0);
*/
long os_pidfd_open(pid_t pid, int flags);

/*@ requires which == P_PIDFD;
    requires fd <= INT_MAX;
    requires \valid(info);
    requires options == (WEXITED | WNOHANG | WNOWAIT);
    assigns *info, os_errno, obs_wait_seen, obs_wait_result, obs_wait_fd,
            obs_confirmed, obs_live;
    ensures \result == 0 || \result == -1;
    ensures \result == -1 ==> 1 <= os_errno <= 4095;
    ensures \result == 0 ==> info->si_pid >= 0;
    ensures obs_wait_seen == 1;
    ensures obs_wait_result == \result;
    ensures obs_wait_fd == fd;
    ensures obs_confirmed == (\result == 0 ? 1 : 0);
    ensures obs_live == (\result == 0 && info->si_pid == 0 ? 1 : 0);
*/
int waitid(int which, id_t fd, siginfo_t *info, int options);

/* The observational requires below is the safety property at the call site:
 * a send must be preceded by successful child confirmation of the SAME fd.
 * It does not claim Linux itself refuses other descriptors. */
/*@ requires fd >= 0;
    requires signal == SIGKILL || signal == SIGTERM;
    requires info == \null && flags == 0;
    requires obs_confirmed == 1 && obs_live == 1 && obs_wait_fd == fd;
    assigns os_errno, obs_send_seen, obs_send_result, obs_send_errno,
            obs_send_fd, obs_send_signal;
    ensures \result == 0 || \result == -1;
    ensures \result == -1 ==> 1 <= os_errno <= 4095;
    ensures obs_send_seen == 1;
    ensures obs_send_result == \result;
    ensures obs_send_errno == (\result == -1 ? os_errno : 0);
    ensures obs_send_fd == fd && obs_send_signal == signal;
*/
long os_pidfd_send_signal(int fd, int signal, siginfo_t *info, int flags);

/* The macro only selects fixed-arity declarations for the two syscall forms
 * in production. It does not change either C function body. */
#define syscall(request, ...) os_call_##request(__VA_ARGS__)
#define os_call_SYS_pidfd_open os_pidfd_open
#define os_call_SYS_pidfd_send_signal os_pidfd_send_signal

/*@ requires obs_close_calls == 0;
    assigns os_errno, obs_close_calls, obs_close_fd;
    ensures \result == 0 || \result == -1;
    ensures obs_close_calls == 1;
    ensures obs_close_fd == fd;
    ensures \result == -1 ==> 1 <= os_errno <= 4095;
*/
int close(int fd);

/*@ requires pid > 0;
    requires \valid(status);
    requires options == 0 || options == WNOHANG;
    assigns *status, os_errno, obs_waitpid_seen, obs_waitpid_result,
            obs_waitpid_errno, obs_waitpid_status;
    ensures \result == -1 || \result == 0 || \result == pid;
    ensures \result == 0 ==> options == WNOHANG;
    ensures \result == -1 ==> 1 <= os_errno <= 4095;
    ensures obs_waitpid_seen == 1 && obs_waitpid_result == \result;
    ensures obs_waitpid_errno == (\result == -1 ? os_errno : 0);
    ensures obs_waitpid_status == (\result > 0 ? *status : 0);
*/
pid_t waitpid(pid_t pid, int *status, int options);
#endif
