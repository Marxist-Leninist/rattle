// SPDX-License-Identifier: Apache-2.0
/* CBMC only. The Linux headers supply real wait macros, constants and types.
 * Only the calls out of linux.c are redirected, after system declarations. */
#define _GNU_SOURCE
#include <errno.h>
#include <signal.h>
#include <spawn.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>

static int any_int(void) { int x; __CPROVER_havoc_object(&x); return x; }
static unsigned any_unsigned(void) { unsigned x; __CPROVER_havoc_object(&x); return x; }
static _Bool any_bool(void) { _Bool x; __CPROVER_havoc_object(&x); return x; }

#define check(p) __CPROVER_assert((p), #p)
#define assume(p) __CPROVER_assume(p)
#ifdef COVERAGE
#define witness(p) __CPROVER_cover(p)
#else
#define witness(p) ((void)0)
#endif
#undef errno
#define errno simulated_errno
static int simulated_errno;

static int linux_errno(void) {
    int e = any_int();
    assume(1 <= e && e <= 4095);
    return e;
}

/* OS observations are chosen independently of the implementation's result.
 * Retry budget includes both interrupts and nonterminal wait statuses. */
enum { WAIT, STOP, RELEASE, SPAWN };
static int operation;
static int pid_arg, poll_arg, fd_arg, force_arg, error_code;
static unsigned retries, wait_calls, signals, closes, open_calls, open_retries, send_retries;
static unsigned queries;
static _Bool policy_ok, need_open;
static int policy_error, open_error, observed_pid;
static _Bool policy_failed, ignored, no_wait, custom, open_failed;

static void custom_handler(int sig) { (void)sig; }

static int query_policy(int sig, const struct sigaction *newact, struct sigaction *old) {
    check(operation == SPAWN || operation == STOP);
    check(!queries && !open_calls && !wait_calls && sig == SIGCHLD && !newact && old);
    ++queries;
    if (policy_failed) {
        errno = policy_error;
        return -1;
    }
    old->sa_handler = ignored ? SIG_IGN : custom ? custom_handler : SIG_DFL;
    old->sa_flags = any_int();
    assume(((old->sa_flags & SA_NOCLDWAIT) != 0) == no_wait);
    policy_ok = !ignored && !custom && !no_wait;
    errno = any_int();
    return 0;
}

static int choose_policy(void) {
    policy_failed = any_bool();
    ignored = any_bool();
    custom = any_bool();
    no_wait = any_bool();
    policy_error = linux_errno();
    return policy_failed ? policy_error : (ignored || custom || no_wait) ? ENOTSUP : 0;
}

static void choose_open(void) {
    open_error = linux_errno();
    assume(open_error != EINTR);
    open_retries = any_unsigned();
    assume(open_retries <= 2);
}

enum { RUNNING, FAILED, EXITED, SIGNALED };
static unsigned observation, exit_code, signal_no;
static _Bool core_dumped, send_failed;
static int send_error;

static pid_t observe_pid(pid_t pid, int *status, int options) {
    check(operation == WAIT);
    check(pid > 0 && pid == pid_arg);
    check(options == (poll_arg != 0 ? WNOHANG : 0));
    check(wait_calls <= retries);
    errno = any_int();
    if (wait_calls++ < retries) {
        if (any_bool()) {
            errno = EINTR;
            return -1;
        }
        /* A stopped or continued tracee. */
        *status = any_bool() ? (int)(signal_no * 256 + 127) : 0xffff;
        return pid;
    }
    if (observation == FAILED) {
        errno = error_code;
        return -1;
    }
    if (observation == RUNNING) return 0;
    /* Linux terminal status encoding, independent of glibc decoding. */
    *status = observation == EXITED ? (int)(256 * exit_code)
        : (int)signal_no + (core_dumped ? 128 : 0);
    return pid;
}

static int observe_fd(idtype_t kind, id_t fd, siginfo_t *info, int flags) {
    check(operation == STOP);
    if (need_open) check(open_calls == open_retries + 1 && !open_failed);
    else check(!open_calls && !queries);
    check(kind == P_PIDFD && fd_arg >= 0 && fd == (id_t)fd_arg);
    check(flags == (WEXITED | WNOHANG | WNOWAIT));
    check(wait_calls <= retries && signals == 0);
    errno = any_int();
    if (wait_calls++ < retries) {
        /* The next successful call writes si_pid even after interruption. */
        info->si_pid = any_int();
        errno = EINTR;
        return -1;
    }
    if (observation == FAILED) {
        errno = error_code;
        return -1;
    }
    info->si_pid = observation == RUNNING ? 0 : observed_pid;
    return 0;
}

static long model_SYS_pidfd_send_signal(int fd, int sig, const void *info, unsigned flags) {
    check(operation == STOP);
    check(wait_calls == retries + 1 && observation == RUNNING);
    check(fd_arg >= 0 && fd == fd_arg && signals <= send_retries);
    check(sig == (force_arg != 0 ? SIGKILL : SIGTERM));
    check(info == NULL && flags == 0);
    if (signals++ < send_retries) {
        errno = EINTR;
        return -1;
    }
    errno = send_failed ? send_error : any_int();
    return send_failed ? -1 : 0;
}

static int close_handle(int fd) {
    check(operation == RELEASE);
    check(fd_arg >= 0 && fd == fd_arg && closes == 0);
    ++closes;
    errno = linux_errno();
    return any_bool() ? 0 : -1;
}

/* Observe the spawn protocol, tracking ownership by object identity. */
enum stage { ALLOC, ACTIONS, CLOSE_FROM, ATTR, MASK, DEFAULTS, FLAGS, LAUNCH, OPEN_FD, DONE };
static unsigned failure, next;
static _Bool failed;
static char **owned;
static const char *program;
static posix_spawn_file_actions_t *actions_live;
static posix_spawnattr_t *attr_live;
static sigset_t *empty_mask, *default_set;
static unsigned defaults_bits;

static int step(unsigned stage) {
    check(operation == SPAWN && next == stage && !failed);
    errno = any_int();  /* posix_spawn* returns errors directly */
    if (failure == stage) {
        failed = 1;
        return error_code;
    }
    ++next;
    return 0;
}

static void *make_vector(size_t count, size_t width) {
    check(queries == 1 && policy_ok);
    check(count >= 2 && count <= 4097 && width == sizeof(char *));
    if (step(ALLOC)) return NULL;
    /* CBMC models allocation success here. The ALLOC stage models NULL. */
    owned = calloc(count, width);
    check(owned != NULL);
    return owned;
}

static void drop_vector(void *p) {
    check(p != NULL && p == owned && !actions_live && !attr_live);
    check(failed || next == DONE);
    free(p);
    owned = NULL;
}

static int init_actions(posix_spawn_file_actions_t *a) {
    check(owned != NULL && !actions_live && a != NULL);
    int rc = step(ACTIONS);
    if (!rc) actions_live = a;
    return rc;
}

static int close_from(posix_spawn_file_actions_t *a, int first) {
    check(actions_live && a == actions_live && first == 3);
    return step(CLOSE_FROM);
}

static int init_attr(posix_spawnattr_t *a) {
    check(actions_live && !attr_live && a != NULL);
    int rc = step(ATTR);
    if (!rc) attr_live = a;
    return rc;
}

static int empty_set(sigset_t *s) {
    check(attr_live && !failed && next == MASK && !default_set && s != NULL);
    if (!empty_mask) empty_mask = s;
    else {
        check(s != empty_mask);
        default_set = s;
    }
    return 0;
}

static int add_signal(sigset_t *s, int sig) {
    check(default_set && s == default_set && !failed && next == MASK);
    check(sig == SIGINT || sig == SIGTERM || sig == SIGPIPE);
    defaults_bits |= 1u << sig;
    return 0;
}

static int set_mask(posix_spawnattr_t *a, const sigset_t *s) {
    check(attr_live && a == attr_live && empty_mask && s == empty_mask);
    return step(MASK);
}

static int set_defaults(posix_spawnattr_t *a, const sigset_t *s) {
    check(attr_live && a == attr_live && default_set && s == default_set);
    check(defaults_bits == ((1u << SIGINT) | (1u << SIGTERM) | (1u << SIGPIPE)));
    return step(DEFAULTS);
}

static int set_flags(posix_spawnattr_t *a, short flags) {
    check(attr_live && a == attr_live);
    check(flags == (POSIX_SPAWN_SETSIGMASK | POSIX_SPAWN_SETSIGDEF));
    return step(FLAGS);
}

static int launch(pid_t *pid, const char *path, const posix_spawn_file_actions_t *a,
                  const posix_spawnattr_t *attr, char *const argv[], char *const envp[]) {
    check(actions_live && actions_live == a && attr_live && attr_live == attr);
    check(path == program && argv == owned && argv[0] == path && envp[0] == NULL);
    int rc = step(LAUNCH);
    if (!rc) *pid = pid_arg;
    return rc;
}

static long model_SYS_pidfd_open(pid_t pid, unsigned flags) {
    check(pid == pid_arg && pid > 0 && flags == 0);
    check(operation == SPAWN || operation == STOP);
    check(queries == 1 && policy_ok);
    if (operation == SPAWN) check(!failed && next == OPEN_FD);
    else check(need_open);
    check(open_calls <= open_retries && wait_calls == 0 && !signals);
    if (open_calls++ < open_retries) {
        errno = EINTR;
        return -1;
    }
    if (operation == SPAWN ? step(OPEN_FD) != 0 : open_failed) {
        errno = open_error;
        return -1;
    }
    errno = any_int();
    return fd_arg;
}

static int destroy_attr(posix_spawnattr_t *a) {
    check(attr_live && attr_live == a && actions_live && owned);
    check(failed || next == DONE);
    attr_live = NULL;
    errno = any_int();
    return 0;
}

static int destroy_actions(posix_spawn_file_actions_t *a) {
    check(actions_live && actions_live == a && !attr_live && owned);
    check(failed || next == DONE);
    actions_live = NULL;
    errno = any_int();
    return 0;
}

/* Interpose only on calls made inside the actual implementation. */
#define sigaction(...) query_policy(__VA_ARGS__)
#define waitpid observe_pid
#define waitid observe_fd
#define syscall(nr, ...) model_##nr(__VA_ARGS__)
#define close close_handle
#define calloc make_vector
#define free drop_vector
#define posix_spawn_file_actions_init init_actions
#define posix_spawn_file_actions_addclosefrom_np close_from
#define posix_spawnattr_init init_attr
#define sigemptyset empty_set
#define sigaddset add_signal
#define posix_spawnattr_setsigmask set_mask
#define posix_spawnattr_setsigdefault set_defaults
#define posix_spawnattr_setflags set_flags
#define posix_spawn launch
#define posix_spawnattr_destroy destroy_attr
#define posix_spawn_file_actions_destroy destroy_actions
#include "linux.c"
#include "suffix.inc"
#undef calloc
#undef free

static void choose_retries(void) {
    retries = any_unsigned();
    assume(retries <= 2);
    error_code = linux_errno();
    assume(error_code != EINTR);
}

void verify_wait(void) {
    operation = WAIT;
    pid_arg = any_int();
    poll_arg = any_int();
    choose_retries();
    observation = any_unsigned();
    assume(observation <= SIGNALED);
    assume(observation != RUNNING || poll_arg != 0);
    exit_code = any_unsigned();
    assume(exit_code <= 255);
    signal_no = any_unsigned();
    assume(signal_no >= 1 && signal_no <= 64);
    core_dumped = any_bool();

    int result = rt_child_wait(pid_arg, poll_arg);
    if (pid_arg <= 0) {
        check(result == -EINVAL && wait_calls == 0);
        witness(pid_arg == 0);
        return;
    }
    check(wait_calls == retries + 1);
    if (observation == FAILED) check(result == -error_code);
    if (observation == RUNNING) check(result == 0);
    if (observation == EXITED) check(result == (int)exit_code + 1);
    if (observation == SIGNALED) check(result == (int)signal_no + 256);
    witness(observation == FAILED && retries == 2);
    witness(result == 0 && retries == 2);
    witness(result == 256 && poll_arg == 0);
    witness(result == 320 && core_dumped && retries == 2);
}

void verify_stop(void) {
    operation = STOP;
    int initial_fd = any_int();
    need_open = initial_fd < 0;
    fd_arg = initial_fd >= 0 ? initial_fd : any_int();
    assume(fd_arg >= 0);
    _Bool missing = any_bool();
    int policy = choose_policy();
    choose_open();
    open_failed = any_bool();
    force_arg = any_int();
    pid_arg = any_int();
    observed_pid = any_int();
    assume(observed_pid > 0);
    choose_retries();
    observation = any_unsigned();
    assume(observation <= EXITED);
    send_retries = any_unsigned();
    assume(send_retries <= 2);
    send_failed = any_bool();
    send_error = linux_errno();
    assume(send_error != EINTR);

    int fd = initial_fd;
    int result = rt_child_stop(pid_arg, missing ? NULL : &fd, force_arg);
    if (missing || pid_arg <= 0) {
        check(result == EINVAL && fd == initial_fd);
        check(!queries && !open_calls && !wait_calls && !signals);
        witness(missing && pid_arg > 0);
        witness(!missing && pid_arg == 0);
        return;
    }
    check(queries == (initial_fd < 0 ? 1 : 0));
    if (initial_fd < 0 && policy) {
        check(result == policy && fd == initial_fd);
        check(!open_calls && !wait_calls && !signals);
        witness(policy_failed);
        witness(!policy_failed && no_wait && !ignored && !custom);
        return;
    }
    check(open_calls == (initial_fd < 0 ? open_retries + 1 : 0));
    if (initial_fd < 0 && open_failed) {
        check(result == open_error && fd == -open_error);
        check(!wait_calls && !signals);
        witness(initial_fd == INT32_MIN && open_retries == 2);
        return;
    }
    check(fd == fd_arg && wait_calls == retries + 1);
    check(signals == (observation == RUNNING ? send_retries + 1 : 0));
    if (observation == FAILED) check(result == error_code);
    if (observation == EXITED) check(result == 0);
    if (observation == RUNNING) {
        if (send_failed && send_error != ESRCH) check(result == send_error);
        else check(result == 0);
    }
    witness(observation == FAILED && retries == 2);
    witness(observation == EXITED && retries == 2);
    witness(signals && !force_arg && !send_failed && initial_fd == 0);
    witness(signals && force_arg && send_failed && send_error == ESRCH);
    witness(signals && send_failed && send_error != ESRCH && retries == 2);
    witness(open_calls == 3 && wait_calls == 3 && signals == 3);
}

void verify_release(void) {
    operation = RELEASE;
    fd_arg = any_int();
    rt_child_release(fd_arg);
    check(closes == (fd_arg >= 0 ? 1 : 0));
    witness(closes && fd_arg == 0);
    witness(!closes && fd_arg == INT32_MIN);
}

static void choose_spawn(unsigned first) {
    operation = SPAWN;
    choose_open();
    pid_arg = any_int();
    fd_arg = any_int();
    assume(pid_arg > 0 && fd_arg >= 0);
    error_code = linux_errno();
    failure = any_unsigned();
    assume(failure >= first && failure <= DONE);
    next = first;
}

static void check_spawn(int result, int fd) {
    check(!owned && !attr_live && !actions_live);
    check(next == failure && failed == (failure != DONE));
    if (failure == ALLOC) check(result == -ENOMEM && fd == -1);
    else if (failure < OPEN_FD) check(result == -error_code && fd == -1);
    else if (failure == OPEN_FD) check(result == pid_arg && fd == -open_error);
    else check(result == pid_arg && fd == fd_arg);
    check(open_calls == (failure >= OPEN_FD ? open_retries + 1 : 0));
    witness(failure == ACTIONS);
    witness(failure == CLOSE_FROM);
    witness(failure == ATTR);
    witness(failure == MASK);
    witness(failure == DEFAULTS);
    witness(failure == FLAGS);
    witness(failure == LAUNCH);
    witness(failure == OPEN_FD && open_error == 4095 && open_retries == 2);
    witness(failure == DONE && fd == 0);
}

void verify_spawn(void) {
    choose_spawn(ALLOC);
    int policy = choose_policy();
    uint8_t data[8];
    __CPROVER_havoc_object(&data);
    size_t len = any_unsigned();
    assume(len <= sizeof(data));
    program = (char *)data;
    int fd = any_int();
    int result = rt_child_spawn(data, len, &fd);
    if (len < 2 || data[0] != '/' || data[len - 1] != 0) {
        check(result == -EINVAL && fd == -1 && next == ALLOC && !failed && !queries && !open_calls);
        witness(len == 0);
        return;
    }
    check(queries == 1);
    if (policy) {
        check(result == -policy && fd == -1 && next == ALLOC && !failed && !open_calls);
        witness(policy_failed);
        witness(!policy_failed && ignored && !no_wait);
        witness(!policy_failed && !ignored && custom && !no_wait);
        witness(!policy_failed && !ignored && !custom && no_wait);
        return;
    }
    check_spawn(result, fd);
    witness(failure == ALLOC);
    witness(len == sizeof(data) && failure == DONE);
}

void verify_suffix(void) {
    /* Opaque interior arguments. Only argv[0] is read by the C suffix.
     * The model exchanges the complete vector with glibc by identity. */
    choose_spawn(ACTIONS);
    /* The prefix already observed a compatible SIGCHLD policy. */
    queries = 1;
    policy_ok = 1;
    size_t argc = any_unsigned();
    assume(1 <= argc && argc <= 4096);
    owned = malloc((argc + 1) * sizeof(char *));
    check(owned != NULL);
    program = "/";
    owned[0] = (char *)program;
    owned[argc] = NULL;
    int fd = -1;
    int result = spawn_suffix(owned, &fd);
    check_spawn(result, fd);
    witness(argc == 4096 && failure == DONE);
}
