// SPDX-License-Identifier: Apache-2.0
// Logical fields and contracts for a single target sharing one runqueue with idle.
#define check(c) __CPROVER_assert((c), #c)
#define assume(c) __CPROVER_assume(c)
#ifdef REACH
#define reach(c) __CPROVER_cover(c)
#else
#define reach(c) ((void)0)
#endif
typedef _Bool bool;
typedef unsigned long u64;
#define true 1
#define false 0
#define NULL ((void*)0)
#define CONFIG_SMP 1
#define IS_ENABLED(x) 0
#define __always_inline inline
#define __sched
#define notrace
#define likely(c) (c)
#define unlikely(c) (c)
#define READ_ONCE(x) (observe_state_read(),(x))
#define WRITE_ONCE(x,y) ((x)=(y))
#define WARN_ON_ONCE(c) check(!(c))
#define TASK_RUNNING 0U
#define TASK_INTERRUPTIBLE 1U
#define TASK_UNINTERRUPTIBLE 2U
#define __TASK_TRACED 8U
#define TASK_WAKEKILL 256U
#define TASK_KILLABLE (TASK_WAKEKILL|TASK_UNINTERRUPTIBLE)
#define TASK_WAKING 512U
#define TASK_NOLOAD 1024U
#define TASK_RTLOCK_WAIT 4096U
#define TASK_FROZEN 32768U
#define TIF_SIGPENDING 2
#define TIF_NOTIFY_SIGNAL 17
#define JOBCTL_PTRACE_FROZEN (1UL<<24)
#define JOBCTL_STOPPED (1UL<<26)
#define JOBCTL_TRACED (1UL<<27)
#define JOBCTL_PENDING_MASK ((1UL<<17)|(1UL<<19)|(1UL<<20))
#define JOBCTL_TRAP_FREEZE (1UL<<23)
#define PF_EXITING 4U
#define PF_KTHREAD 0x200000U
#define SIGNAL_GROUP_EXIT 4U
#define SIGKILL 9
#define SIGTERM 15
#define SIGCONT 18
#define SIGRTMIN 32
#define ERESTARTSYS 512
#define EAGAIN 11
#define SM_MASK_PREEMPT (~0U)
#define _NSIG_WORDS 1
#define sigmask(sig) (1UL<<((sig)-1))
#define sigismember(set,n) (!!((set)->sig[0] & sigmask(n)))
#define sigaddset(set,n) ((set)->sig[0] |= sigmask(n))
#define PENDING(p,b) has_pending_signals(&(p)->signal, (b))
#define WF_TTWU 1
#define WF_MIGRATED 2
#define ENQUEUE_WAKEUP 1
#define ENQUEUE_NOCLOCK 2
#define ENQUEUE_MIGRATED 4
#define DEQUEUE_SLEEP 1
#define DEQUEUE_NOCLOCK 2
#define RQCF_UPDATED 1
#define WQ_FLAG_EXCLUSIVE 1
struct task_struct;
struct rq;
struct sched_class { void (*task_woken)(struct rq*,struct task_struct*); };
struct list_head { bool linked; };
struct wait_queue_head { bool lock; };
struct wait_queue_entry { struct list_head entry; unsigned flags; };
typedef struct { unsigned long sig[1]; } sigset_t;
struct sigpending { sigset_t signal; struct list_head list; };
struct signal_struct {
    struct sigpending shared_pending;
    unsigned flags;
    int group_exit_code, group_stop_count;
    bool core_state;
    struct task_struct *curr_target;
};
struct sighand { bool siglock; };
struct task_struct {
    unsigned __state, saved_state, flags, thread_flags;
    int on_rq, on_cpu, wake_cpu, pi_lock;
    unsigned long jobctl, nvcsw, nivcsw;
    bool sched_contributes_to_load, in_iowait, ptrace;
    struct sched_class *sched_class;
    void *dl_server;
    struct sigpending pending;
    sigset_t blocked, real_blocked;
    struct signal_struct *signal;
    struct sighand *sighand;
};
struct rq {
    struct task_struct *curr;
    unsigned nr_switches, nr_uninterruptible, clock_update_flags, nr_iowait;
    u64 idle_stamp, avg_idle, max_idle_balance_cost;
};
struct rq_flags { int unused; };
struct kernel_siginfo { int si_signo,si_code,si_errno,si_pid,si_uid; };
struct sigqueue { struct list_head list; struct kernel_siginfo info; };
struct multiprocess_signals { sigset_t signal; };
enum pid_type { PIDTYPE_PID, PIDTYPE_TGID, PIDTYPE_PGID };
enum { TRACE_SIGNAL_IGNORED, TRACE_SIGNAL_ALREADY_PENDING, TRACE_SIGNAL_DELIVERED,
       TRACE_SIGNAL_OVERFLOW_FAIL, TRACE_SIGNAL_LOSE_INFO };
static struct rq runqueue;
static struct task_struct target, idle, sender, sibling, *current;
static struct signal_struct group;
static struct sched_class cls;
static struct sighand handlers;
static struct sigqueue queue_entry;
static bool rq_locked, wait_locked, alloc_ok, accept_signal, fatal_disposition, target_frozen;
static unsigned schedule_fences, wake_fences, active_wakes, deactivations, kicks;
static int trace_result, arrival, number;
static bool paired, litmus, sampled_sleep, sampled_wake;
static unsigned visible_state, visible_pending, read_state, read_pending;
// Project the order of the two tested loads onto distinct coherence ranks.
// A full barrier requires a local store to be globally visible before the load.
static void observe_state_read(void) {
    if (litmus && current == &sender && !sampled_wake) {
        sampled_wake = true;
        if (wake_fences) assume(visible_pending < read_state);
    }
}
static void observe_flag_read(unsigned bit) {
    if (litmus && current == &target && bit == TIF_SIGPENDING && !sampled_sleep) {
        sampled_sleep = true;
        if (schedule_fences) assume(visible_state < read_pending);
    }
}
static unsigned arbitrary(void) {
    unsigned value;
    __CPROVER_havoc_object(&value);
    return value;
}
static unsigned long arbitrary_word(void) {
    unsigned long value;
    __CPROVER_havoc_object(&value);
    return value;
}
static void init_target(void) {
    target.signal = &group;
    group.curr_target = &target;
    target.sighand = &handlers;
    target.sched_class = &cls;
    target.on_rq = target.on_cpu = 1;
    runqueue.curr = current = &target;
}
static void acquire_rq(void) {
    check(!rq_locked);
    rq_locked = true;
}
static void release_rq(void) {
    check(rq_locked);
    rq_locked = false;
}
static struct rq *acquire_target_rq(struct task_struct *p) {
    check(p == &target || (paired && p == &sibling));
    acquire_rq();
    return &runqueue;
}
static void activate_task(struct rq *rq, struct task_struct *p, int flags) {
    check(rq_locked && rq == &runqueue && p == &target);
    check(!p->on_rq && !p->on_cpu && p->__state == TASK_WAKING);
    check(flags == (ENQUEUE_WAKEUP | ENQUEUE_NOCLOCK));
    p->on_rq = 1;
    ++active_wakes;
}
static void deactivate_task(struct rq *rq, struct task_struct *p, int flags) {
    check(rq_locked && rq == &runqueue && p == &target);
    check(p->on_rq && p->on_cpu && flags == (DEQUEUE_SLEEP | DEQUEUE_NOCLOCK));
    p->on_rq = 0;
    ++deactivations;
}
static struct task_struct *pick_next_task(struct rq *rq, struct task_struct *prev, struct rq_flags *rf) {
    check(rq_locked && rq == &runqueue && prev == &target);
    return prev->on_rq ? prev : &idle;
}
static struct rq *context_switch(struct rq *rq, struct task_struct *prev, struct task_struct *next, struct rq_flags *rf) {
    check(rq_locked && rq->curr == next && prev == &target && next == &idle);
    prev->on_cpu = 0;
    next->on_cpu = 1;
    release_rq();
    return rq;
}
#define test_tsk_thread_flag(p,n) (observe_flag_read(n), !!((p)->thread_flags & (1U<<(n))))
#define set_tsk_thread_flag(p,n) ((p)->thread_flags |= (1U<<(n)))
#define lockdep_assert_held(l) check(*(l))
#define lockdep_assert_rq_held(r) check(rq_locked)
#define smp_processor_id() 0
#define cpu_rq(cpu) (&runqueue)
#define task_cpu(p) 0
#define task_rq(p) (&runqueue)
#define task_on_rq_queued(p) ((p)->on_rq)
#define task_on_cpu(r,p) ((p)->on_cpu)
#define rq_lock(r,f) acquire_rq()
#define __task_rq_lock(p,f) acquire_target_rq(p)
#define __task_rq_unlock(r,f) release_rq()
#define rq_unlock(r,f) release_rq()
#define raw_spin_rq_unlock_irq(r) release_rq()
#define smp_mb__after_spinlock() do { if (rq_locked) ++schedule_fences; else ++wake_fences; } while (0)
#define smp_rmb() ((void)0)
#define smp_acquire__after_ctrl_dep() ((void)0)
#define smp_load_acquire(p) (*(p))
#define smp_cond_load_acquire(p,condition) check(!*(p))
#define select_task_rq(p,cpu,flags) 0
#define ttwu_queue_wakelist(p,cpu,flags) false
#define guard(x) ignored_guard
#define ignored_guard() ((void)0)
#define scoped_guard(name,lock) for (bool once=true;once;once=false)
#define trace_sched_waking(p) ((void)0)
#define trace_sched_wakeup(p) check((p)->__state == TASK_RUNNING)
#define ttwu_stat(p,cpu,flags) ((void)0)
#define update_rq_clock(r) ((void)0)
#define wakeup_preempt(r,p,f) ((void)0)
#define rq_unpin_lock(r,f) ((void)0)
#define rq_repin_lock(r,f) ((void)0)
#define rq_clock(r) 0UL
#define update_avg(a,b) ((void)0)
#define atomic_dec(p) (--*(p))
#define atomic_inc(p) (++*(p))
#define delayacct_blkio_end(p) ((void)0)
#define delayacct_blkio_start() ((void)0)
#define psi_ttwu_dequeue(p) ((void)0)
#define set_task_cpu(p,cpu) check(false)
#define schedule_debug(p,m) ((void)0)
#define sched_feat(x) false
#define hrtick_clear(r) ((void)0)
#define local_irq_disable() ((void)0)
#define rcu_note_context_switch(p) ((void)0)
#define clear_tsk_need_resched(t) ((void)0)
#define clear_preempt_need_resched() ((void)0)
#define RCU_INIT_POINTER(p,v) ((p)=(v))
#define migrate_disable_switch(r,p) ((void)0)
#define psi_sched_switch(p,n,s) ((void)0)
#define trace_sched_switch(m,p,n,s) ((void)0)
#define __balance_callbacks(r) ((void)0)
#define kick_process(t) (++kicks)
#define cgroup_task_frozen(t) target_frozen
#define task_is_stopped_or_traced(t) ((t)->jobctl & (JOBCTL_STOPPED|JOBCTL_TRACED))
#define task_curr(p) ((p)->on_cpu)
#define thread_group_empty(p) (!paired)
#define next_thread(p) ((p)==&target && paired ? &sibling : &target)
#define sig_fatal(p,s) fatal_disposition
#define sig_kernel_coredump(n) false
#define __for_each_thread(g,t) for ((t)=&target; (t)!=NULL; (t)=((t)==&target && paired ? &sibling : NULL))
#define task_clear_jobctl_pending(t,m) ((t)->jobctl &= ~(m))
#define prepare_signal(n,t,f) accept_signal
#define is_si_special(p) false
#define __sigqueue_alloc(n,t,g,o,f) (alloc_ok ? &queue_entry : NULL)
#define list_add_tail(e,h) ((e)->linked = true)
#define SEND_SIG_NOINFO NULL
#define SEND_SIG_PRIV ((struct kernel_siginfo *)1UL)
#define clear_siginfo(p) (*(p)=(struct kernel_siginfo){0})
#define copy_siginfo(d,s) (*(d)=*(s))
#define task_tgid_nr_ns(p,ns) 2
#define from_kuid_munged(ns,uid) 0
#define rcu_read_lock() ((void)0)
#define rcu_read_unlock() ((void)0)
#define SI_USER 0
#define SI_KERNEL 128
#define signalfd_notify(t,n) ((void)0)
#define hlist_for_each_entry(item,head,node) for ((item)=NULL;false;)
#define sigdelsetmask(s,m) ((void)0)
#define sig_kernel_stop(n) false
#define sigdelset(s,n) ((void)0)
#define trace_signal_generate(n,i,t,g,result) (trace_result=(result))
#define spin_lock_irqsave(l,f) do { check(!wait_locked); wait_locked=true; } while (0)
#define spin_unlock_irqrestore(l,f) do { check(wait_locked); wait_locked=false; } while (0)
#define list_del_init(e) ((e)->linked=false)
#define list_empty(e) (!(e)->linked)
#define __add_wait_queue_entry_tail(h,e) ((e)->entry.linked=true)
#define __add_wait_queue(h,e) ((e)->entry.linked=true)
static void publish_sleep_state(unsigned state);
#define set_current_state(s) publish_sleep_state(s)
static int wake_up_state(struct task_struct *, unsigned int);
static void signal_wake_up_state(struct task_struct *,unsigned int);
