// SPDX-License-Identifier: Apache-2.0
// CBMC-only model of the lower-level operations used by the extracted code.
// No system headers, ABI layout assumptions or real signal delivery.
#define check(c) __CPROVER_assert((c), #c)
#define assume(c) __CPROVER_assume(c)
#ifdef REACH
#define reach(c) __CPROVER_cover(c)
#else
#define reach(c) ((void)0)
#endif
#define NULL ((void *)0)
#define __user
#define unlikely(x) (x)
#define SYSCALL_DEFINE2(name,t,x,u,y) int name(t x,u y)
#define SYSCALL_DEFINE4(name,t,x,u,y,v,z,w,a) int name(t x,u y,v z,w a)
#define EPERM 1
#define ESRCH 3
#define EBADF 9
#define EAGAIN 11
#define EINVAL 22
#define O_RDWR 2
#define O_NONBLOCK 2048
#define O_CLOEXEC 524288
#define PIDFD_NONBLOCK O_NONBLOCK
#define P_ALL 0
#define P_PID 1
#define P_PGID 2
#define P_PIDFD 3
#define WNOHANG 1
#define WSTOPPED 2
#define WEXITED 4
#define WCONTINUED 8
#define WNOWAIT 0x1000000
#define __WNOTHREAD 0x20000000
#define __WALL 0x40000000
#define __WCLONE 0x80000000u
#define SI_TKILL (-6)

typedef int pid_t;
typedef struct { int si_signo, si_code; } kernel_siginfo_t;
typedef kernel_siginfo_t siginfo_t;
enum pid_type { PIDTYPE_PID, PIDTYPE_TGID, PIDTYPE_PGID, PIDTYPE_SID, PIDTYPE_MAX };
struct pid { int tag; };
struct file { const int *f_op; struct pid *private_data; unsigned f_flags; };
struct fd { struct file *file; };
struct waitid_info { int unused; };
struct rusage { int unused; };
struct wait_opts {
    enum pid_type wo_type;
    struct pid *wo_pid;
    unsigned wo_flags;
    struct waitid_info *wo_info;
    struct rusage *wo_rusage;
};

static int arbitrary(void) {
    int x;
    __CPROVER_havoc_object(&x);
    return x;
}
static long arbitrary_long(void) {
    long x;
    __CPROVER_havoc_object(&x);
    return x;
}
enum outcome { NO_PID, NO_TASK, NO_SLOT, NO_FILE, BAD_NAMESPACE, DISPATCH };
static int outcome, number, slot, signal_number, dispatch_rc;
static int pidrefs, file_refs, reserved, installed, lookups, sent;
static int put_pid_calls, wait_calls;
static long wait_rc;
static unsigned expected_wait_flags;
static struct waitid_info *expected_wait_info;
static struct rusage *expected_wait_rusage;
static int pidfd_fops;
static struct file object;
static struct pid child, replacement, bad_pid;
static struct file bad_file;
#define ERR_PTR(e) (&bad_pid)
#define PTR_ERR(p) ((void *)(p) == (void *)&bad_file ? -12 : -EBADF)
#define IS_ERR(p) ((void *)(p) == (void *)&bad_pid || (void *)(p) == (void *)&bad_file)

static struct pid *find_get_pid(int nr) {
    check(nr == number);
    check(lookups == 0);
    ++lookups;
    if (outcome == NO_PID) return NULL;
    ++pidrefs;
    return installed ? &replacement : &child;
}
static int pid_has_task(struct pid *p, enum pid_type kind) {
    check(p == &child && kind == PIDTYPE_TGID);
    return outcome != NO_TASK;
}
static void get_pid(struct pid *p) {
    check(p == &child && pidrefs > 0);
    ++pidrefs;
}
static void put_pid(struct pid *p) {
    check(p == &child && pidrefs > 0);
    --pidrefs;
    ++put_pid_calls;
}
static int get_unused_fd_flags(int flags) {
    check(!reserved && !installed && (flags & O_CLOEXEC));
    if (outcome == NO_SLOT) return -24;
    reserved = 1;
    return slot;
}
static void put_unused_fd(int fd) {
    check(fd == slot && reserved && !installed);
    reserved = 0;
}
static struct file *anon_inode_getfile(const char *name, const int *ops,
                                        struct pid *p, unsigned flags) {
    check(reserved && ops == &pidfd_fops && p == &child);
    if (outcome == NO_FILE) return &bad_file;
    object.f_op = ops;
    object.private_data = p;
    object.f_flags = flags;
    return &object;
}
static void fd_install(int fd, struct file *f) {
    check(reserved && !installed && fd == slot && f == &object && pidrefs == 2);
    installed = 1;
    reserved = 0;
}
static struct fd fdget(unsigned fd) {
    check(installed && fd == (unsigned)slot && !file_refs);
    ++file_refs;
    struct fd got = { &object };
    return got;
}
static void fdput(struct fd f) {
    check(f.file == &object && file_refs == 1);
    --file_refs;
}
static int access_pidfd_pidns(struct pid *p) {
    check(p == &child && file_refs == 1);
    return outcome != BAD_NAMESPACE;
}
static void prepare_kill_siginfo(int signo, kernel_siginfo_t *info) {
    check(signo == signal_number);
    info->si_signo = signo;
    info->si_code = 0;
}
static int kill_pid_info(int signo, kernel_siginfo_t *info, struct pid *p) {
    check(p == &child);
    check(file_refs == 1 && pidrefs == 1 && !sent);
    check(signo == signal_number && info->si_signo == signo);
    ++sent;
    return dispatch_rc;
}
// Explicit lower-level contract, not an implementation of Linux do_wait.
// It returns an arbitrary signed long, terminates, and preserves the pid/flags
// fields and resource counters. Caller guarantees are checked before return.
static long do_wait(struct wait_opts *wo) {
    check(wo->wo_pid == &child);
    check(wo->wo_type == PIDTYPE_PID);
    check(wo->wo_flags == expected_wait_flags);
    check(wo->wo_info == expected_wait_info);
    check(wo->wo_rusage == expected_wait_rusage);
    check(pidrefs == 2 && !file_refs && lookups == 1 && !wait_calls);
    ++wait_calls;
    return wait_rc;
}
// Paths outside the direct-child, ordinary pidfd and null siginfo interface.
#define current 0
static struct pid *tgid_pidfd_to_pid(const struct file *f) { check(0); return NULL; }
static struct pid *get_task_pid(int x, int t) { check(0); return NULL; }
static struct pid *task_pid(int x) { check(0); return NULL; }
static int copy_siginfo_from_user_any(kernel_siginfo_t *k, siginfo_t *u) {
    check(0);
    return -1;
}
