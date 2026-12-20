// SPDX-License-Identifier: Apache-2.0
// WP model of the Linux interfaces used by the retry loops. The C bodies are
// supplied by check.py directly from the production translation unit.
typedef int int32_t;
typedef int pid_t;
typedef unsigned int id_t;
typedef struct { int si_pid; } siginfo_t;
#define NULL ((void *)0)
#define EINVAL 22
#define EINTR 4
#define ESRCH 3
#define WNOHANG 1
#define WEXITED 4
#define WNOWAIT 16777216
#define P_PIDFD 3
#define SIGTERM 15
#define SIGKILL 9
#define syscall(name,...) name(__VA_ARGS__)
// Equivalent decoding for the nonnegative Linux wait words described below.
#define WIFEXITED(s) ((s)%128 == 0)
#define WIFSIGNALED(s) ((s)%128 > 0 && (s)%128 < 127)
#define WEXITSTATUS(s) ((s)/256)
#define WTERMSIG(s) ((s)%128)

#define errno model_errno
int model_errno, last_word, wait_rc, open_rc, seen_fd, seen_pid, signal_sent, signal_rc;
int expected_pid, expected_flags, expected_signal, expected_fd, closed;

/*@ requires pid == expected_pid && pid > 0;
    requires flags == expected_flags;
    requires \valid(status);
    assigns *status, errno, last_word, wait_rc;
    ensures \result == wait_rc;
    ensures \result == -1 || \result == pid || (\result == 0 && flags == 1);
    ensures \result == -1 ==> 1 <= errno <= 4095;
    ensures \result > 0 ==> *status == last_word && 0 <= last_word <= 65535;
*/
int waitpid(pid_t pid, int *status, int flags);

// Handler identity is abstracted to equal to the default or different.
#define SIGCHLD 17
#define SIG_DFL 0
#define SA_NOCLDWAIT 2
#define ENOTSUP 95
struct sigaction { int sa_handler, sa_flags; };
int policy_rc, handler, policy_flags;

/*@ requires sig == 17 && change == \null && \valid(old);
    assigns old->sa_handler, old->sa_flags, errno, policy_rc, handler, policy_flags;
    ensures \result == policy_rc && -1 <= policy_rc <= 0;
    ensures policy_rc == -1 ==> 1 <= errno <= 4095;
    ensures policy_rc == 0 ==> old->sa_handler == handler && old->sa_flags == policy_flags;
*/
int sigaction(int sig, struct sigaction *change, struct sigaction *old);

/*@ requires pid == expected_pid && pid > 0 && flags == 0;
    assigns errno, open_rc;
    ensures \result == open_rc;
    ensures -1 <= \result <= 2147483647;
    ensures \result == -1 ==> 1 <= errno <= 4095;
*/
long SYS_pidfd_open(pid_t pid, int flags);

/*@ requires kind == 3 && fd <= 2147483647 && flags == 16777221;
    requires \valid(info);
    assigns info->si_pid, errno, seen_fd, seen_pid;
    ensures \result == -1 || \result == 0;
    ensures \result == -1 ==> 1 <= errno <= 4095 && seen_fd == -1;
    ensures \result == 0 ==> info->si_pid == seen_pid && seen_fd == fd;
*/
int waitid(int kind, id_t fd, siginfo_t *info, int flags);

/*@ requires fd >= 0 && fd == seen_fd && seen_pid == 0;
    requires sig == expected_signal && arg == \null && flags == 0;
    assigns errno, signal_sent, signal_rc;
    ensures signal_sent == 1 && (\result == 0 || \result == -1);
    ensures \result == signal_rc;
    ensures \result == -1 ==> 1 <= errno <= 4095;
*/
long SYS_pidfd_send_signal(int fd, int sig, void *arg, int flags);

/*@ requires fd >= 0 && fd == expected_fd && closed == 0;
    assigns closed;
    ensures closed == 1;
*/
int close(int fd);
