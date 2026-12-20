// SPDX-License-Identifier: Apache-2.0
// Each harness starts with zero-initialized static state.
static void dispatch(void) {
    struct kernel_siginfo info = {.si_signo = number};
    current = &sender;
    handlers.siglock = true;
    int rc = __send_signal_locked(number, &info, &target, PIDTYPE_TGID, false);
    handlers.siglock = false;
    current = &target;
    check(rc == 0 && !rq_locked);
}
static void publish_sleep_state(unsigned state) {
    check(wait_locked);
    if (arrival == 1) dispatch();
    current->__state = state;
}

// One sender and a sleeper, with a yield between the wait check and the state store.
void interleaving(void) {
    init_target();
    unsigned phase = arbitrary();
    assume(phase < 4);
    arrival = phase;
    bool kill = arbitrary() & 1U;
    number = kill ? SIGKILL : SIGTERM;
    bool killable = arbitrary() & 1U;
    unsigned mode = killable ? TASK_KILLABLE : TASK_INTERRUPTIBLE;
    alloc_ok = arbitrary() & 1U;
    accept_signal = true;
    fatal_disposition = kill || (arbitrary() & 1U);
    bool wakes = !killable || fatal_disposition;
    struct wait_queue_head q = {0};
    struct wait_queue_entry entry = {0};
    entry.flags = arbitrary() & WQ_FLAG_EXCLUSIVE;
    entry.entry.linked = arbitrary() & 1U;
    if (arrival == 0) dispatch();
    long result = prepare_to_wait_event(&q, &entry, mode);
    check(!wait_locked);
    check((result == -ERESTARTSYS) == (arrival == 0 && wakes));
    check(entry.entry.linked == (result == 0));
    if (arrival == 2) dispatch();
    if (!result) __schedule(0);
    if (arrival == 3) dispatch();
    check(!rq_locked);
    check(group.shared_pending.signal.sig[0] == sigmask(number));
    check(task_sigpending(&target));
    check(fatal_signal_pending(&target) == fatal_disposition);
    check((group.flags == SIGNAL_GROUP_EXIT) == fatal_disposition);
    check(group.group_exit_code == (fatal_disposition ? number : 0));
    check(target.pending.signal.sig[0] == (fatal_disposition ? sigmask(SIGKILL) : 0));
    check(queue_entry.list.linked == (!kill && alloc_ok));
    check(trace_result == (!kill && !alloc_ok ? TRACE_SIGNAL_LOSE_INFO : TRACE_SIGNAL_DELIVERED));
    check(target.on_rq == wakes);
    check(target.__state == (wakes ? TASK_RUNNING : mode));
    check(deactivations == (arrival == 3 || !wakes));
    check(active_wakes == (arrival == 3 && wakes));
    check(runqueue.nr_uninterruptible == !wakes);
    check(schedule_fences == (result == 0));
    check(wake_fences == 1);
    check(kicks == (arrival < 2 || !wakes));
    reach(arrival == 0 && result == -ERESTARTSYS);
    reach(arrival == 1 && target.on_rq && !deactivations);
    reach(arrival == 2 && !kicks && target.on_rq);
    reach(arrival == 3 && kill && active_wakes);
    reach(arrival == 3 && !kill && !killable && active_wakes);
    reach(killable && !fatal_disposition && !target.on_rq);
    reach(!alloc_ok && !kill && active_wakes);
    reach(killable && !kill && fatal_disposition && active_wakes);
}
void pending_bits(void) {
    init_target();
    unsigned long priv = arbitrary_word(), shared = arbitrary_word(), mask = arbitrary_word();
    unsigned state = arbitrary();
    target.thread_flags = arbitrary();
    target.jobctl = arbitrary_word();
    target_frozen = arbitrary() & 1U;
    target.pending.signal.sig[0] = priv;
    group.shared_pending.signal.sig[0] = shared;
    target.blocked.sig[0] = mask;
    bool pending = !!(target.thread_flags & (1U<<2));
    bool notify = !!(target.thread_flags & (1U<<17));
    bool kill = !!(priv & (1UL<<8));
    bool expected = (pending || notify) && ((state & 1U) || ((state & 256U) && kill));
    check(!!signal_pending_state(state, &target) == expected);
    check(!!fatal_signal_pending(&target) == (pending && kill));
    bool ready = ((priv | shared) & ~mask) != 0;
    bool exp = ready || target_frozen || (target.jobctl & ((1UL<<17)|(1UL<<19)|(1UL<<20)|(1UL<<23)));
    check(recalc_sigpending_tsk(&target) == exp);
    check(!!task_sigpending(&target) == (exp || pending));
    reach(notify && !pending && expected);
    reach(kill && pending && !expected);
    reach(!pending && ready && task_sigpending(&target));
    reach(!exp && pending && task_sigpending(&target));
}
void queue_cases(void) {
    init_target();
    number = (arbitrary() & 1U) ? SIGKILL : SIGTERM;
    bool blocked = number != SIGKILL && (arbitrary() & 1U);
    bool duplicate = arbitrary() & 1U;
    bool exiting = arbitrary() & 1U;
    accept_signal = arbitrary() & 1U;
    fatal_disposition = number == SIGKILL;
    alloc_ok = arbitrary() & 1U;
    target.blocked.sig[0] = blocked ? sigmask(number) : 0;
    target.flags = exiting ? PF_EXITING : 0;
    group.shared_pending.signal.sig[0] = duplicate ? sigmask(number) : 0;
    dispatch();
    bool posted = accept_signal && !duplicate;
    check(group.shared_pending.signal.sig[0] == (accept_signal || duplicate ? sigmask(number) : 0));
    check(wake_fences == (posted && !blocked && !exiting));
    check(!!task_sigpending(&target) == (posted && !blocked && !exiting));
    check(queue_entry.list.linked == (posted && number == SIGTERM && alloc_ok));
    check((trace_result == TRACE_SIGNAL_IGNORED) == !accept_signal);
    check((trace_result == TRACE_SIGNAL_ALREADY_PENDING) == (accept_signal && duplicate));
    reach(posted && blocked && !wake_fences);
    reach(posted && exiting && !wake_fences);
    reach(duplicate && accept_signal && !wake_fences);
    reach(!accept_signal && !duplicate && !wake_fences);
}
void saved_state(void) {
    init_target();
    unsigned old = target.__state = arbitrary();
    unsigned saved = target.saved_state = arbitrary();
    unsigned mode = arbitrary();
    int success = 0;
    bool actual = ttwu_state_match(&target, mode, &success);
    check(actual == !!(old & mode));
    check(success == !!((old | saved) & mode));
    check(target.saved_state == (!(old & mode) && (saved & mode) ? TASK_RUNNING : saved));
    check(target.__state == old);
    reach(!actual && success && saved && !target.saved_state);
    reach(actual && success && saved && target.saved_state == saved);
    reach(!success && !actual);
}

// A second runnable, preempted member shares the leader's sighand and group.
// SIGTERM may be blocked independently. SIGKILL is never blocked.
void two_threads(void) {
    init_target();
    paired = true;
    sibling = target;
    sibling.on_cpu = 0;
    target.__state = sibling.__state = TASK_INTERRUPTIBLE;
    number = (arbitrary() & 1U) ? SIGKILL : SIGTERM;
    bool block_first = number == SIGTERM && (arbitrary() & 1U);
    bool block_second = number == SIGTERM && (arbitrary() & 1U);
    if (block_first) sigaddset(&target.blocked, number);
    if (block_second) sigaddset(&sibling.blocked, number);
    if (arbitrary() & 1U) group.curr_target = &sibling;
    accept_signal = true;
    alloc_ok = arbitrary() & 1U;
    fatal_disposition = number == SIGKILL || (arbitrary() & 1U);
    bool fatal = fatal_disposition && !(block_first && block_second);
    dispatch();
    bool first = fatal || !block_first;
    bool second = fatal || (block_first && !block_second);
    check(!!task_sigpending(&target) == first);
    check(!!task_sigpending(&sibling) == second);
    check((target.__state == TASK_RUNNING) == first);
    check((sibling.__state == TASK_RUNNING) == second);
    check(!!fatal_signal_pending(&target) == fatal);
    check(!!fatal_signal_pending(&sibling) == fatal);
    check(wake_fences == (unsigned)first + (unsigned)second);
    check(group.group_exit_code == (fatal ? number : 0));
    check(group.shared_pending.signal.sig[0] == sigmask(number));
    reach(!first && second);
    reach(!first && !second);
    reach(first && !second);
    reach(first && second && number == SIGKILL);
    reach(first && second && number == SIGTERM);
}

static unsigned rank(void) { return arbitrary() & 3U; }
// Two local projections of the store-buffering race, one per CPU. This
// checks safety of the paired publications under the stated fence contract.
// It does not establish the hardware or Linux memory model itself.
void publication_order(void) {
    init_target();
    litmus = true;
    visible_state = rank();
    visible_pending = rank();
    read_state = rank();
    read_pending = rank();
    assume(visible_state != visible_pending && visible_state != read_state &&
           visible_state != read_pending && visible_pending != read_state &&
           visible_pending != read_pending && read_state != read_pending);
    target.__state = TASK_INTERRUPTIBLE;
    if (visible_pending < read_pending)
        target.thread_flags = 1U<<TIF_SIGPENDING;
    __schedule(0);
    bool sleep_observed = target.on_rq;
    check(sleep_observed == (visible_pending < read_pending));
    // Replay the waker's local observation at its own read rank.
    init_target();
    target.__state = visible_state < read_state ? TASK_INTERRUPTIBLE : TASK_RUNNING;
    target.thread_flags = 0;
    number = SIGTERM;
    accept_signal = true;
    dispatch();
    bool wake_observed = !kicks;
    check(sampled_sleep && sampled_wake);
    check(wake_observed == (visible_state < read_state));
    check(sleep_observed || wake_observed);
    reach(!sleep_observed && wake_observed);
    reach(sleep_observed && !wake_observed);
    reach(sleep_observed && wake_observed);
}
