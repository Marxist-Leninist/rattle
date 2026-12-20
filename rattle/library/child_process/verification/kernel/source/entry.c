// SPDX-License-Identifier: Apache-2.0
int main(void) {
    outcome = arbitrary();
    assume(NO_PID <= outcome && outcome <= DISPATCH);
    number = arbitrary();
    assume(number > 0);
    slot = arbitrary();
    assume(slot >= 0);
    signal_number = arbitrary();
    assume(signal_number == 9 || signal_number == 15);
    dispatch_rc = arbitrary();
    assume(-4095 <= dispatch_rc && dispatch_rc <= 0);

    int fd = pidfd_open(number, 0);
    check(lookups == 1 && !reserved && !file_refs);
    if (outcome <= NO_FILE) {
        check(!installed && !pidrefs && !sent);
        check(fd == (outcome == NO_PID ? -ESRCH : outcome == NO_TASK ? -EINVAL :
                     outcome == NO_SLOT ? -24 : -12));
        reach(outcome == NO_PID);
        reach(outcome == NO_TASK);
        reach(outcome == NO_SLOT);
        reach(outcome == NO_FILE);
        return 0;
    }
    check(fd == slot && installed && pidrefs == 1 && object.private_data == &child);
    struct waitid_info observation;
    int mode = WEXITED | WNOHANG | WNOWAIT;
    expected_wait_flags = mode;
    expected_wait_info = &observation;
    expected_wait_rusage = NULL;
    wait_rc = arbitrary_long();
    int before_puts = put_pid_calls;
    long rc = kernel_waitid(P_PIDFD, fd, &observation, mode, NULL);
    check(rc == wait_rc && wait_calls == 1);
    check(!file_refs && pidrefs == 1 && put_pid_calls == before_puts + 1);

    int result = pidfd_send_signal(fd, signal_number, NULL, 0);
    check(result == (outcome == BAD_NAMESPACE ? -EINVAL : dispatch_rc));
    check(sent == (outcome == DISPATCH));
    check(!file_refs && pidrefs == 1 && lookups == 1);
    reach(outcome == BAD_NAMESPACE);
    reach(sent && slot == 0);
    reach(sent && slot == 2147483647);
    reach(sent && result == 0 && signal_number == 9);
    reach(sent && result == 0 && signal_number == 15);
    reach(sent && result == -ESRCH);
    return 0;
}

// Additional kernel-wrapper contract cases, beyond the bridge's fixed flags.
int wait_contract(void) {
    outcome = DISPATCH;
    number = arbitrary();
    assume(number > 0);
    slot = arbitrary();
    assume(slot >= 0);
    int nonblock = arbitrary();
    assume(nonblock == 0 || nonblock == 1);
    int nohang = arbitrary();
    assume(nohang == 0 || nohang == 1);
    int which_case = arbitrary();
    assume(0 <= which_case && which_case <= 4);
    int with_rusage = arbitrary();
    assume(with_rusage == 0 || with_rusage == 1);

    int fd = pidfd_open(number, nonblock ? PIDFD_NONBLOCK : 0);
    check(fd == slot && installed && pidrefs == 1);
    struct waitid_info observation;
    struct rusage usage;
    struct rusage *ru = with_rusage ? &usage : NULL;
    int mode = WEXITED | WNOWAIT | (nohang ? WNOHANG : 0);
    int selector = P_PIDFD;
    int descriptor = fd;
    if (which_case == 1) mode |= 16; // Unsupported option.
    if (which_case == 2) mode &= ~WEXITED; // No requested event kind.
    if (which_case == 3) descriptor = -1;
    if (which_case == 4) selector = -1;
    expected_wait_flags = mode | (nonblock ? WNOHANG : 0);
    expected_wait_info = &observation;
    expected_wait_rusage = ru;
    wait_rc = arbitrary_long();
    int before_puts = put_pid_calls;

    long result = kernel_waitid(selector, descriptor, &observation, mode, ru);
    check(installed && !reserved && !file_refs && pidrefs == 1 && lookups == 1);
    if (which_case) {
        check(result == -EINVAL);
        check(wait_calls == 0 && put_pid_calls == before_puts);
        reach(which_case == 1);
        reach(which_case == 2);
        reach(which_case == 3);
        reach(which_case == 4);
        return 0;
    }
    check(wait_calls == 1 && put_pid_calls == before_puts + 1);
    long expected = wait_rc == 0 && !nohang && nonblock ? -EAGAIN : wait_rc;
    check(result == expected);
    reach(wait_rc < 0 && result == wait_rc);
    reach(wait_rc > 0 && result == wait_rc);
    reach(wait_rc == 0 && !nohang && nonblock && result == -EAGAIN);
    reach(wait_rc == 0 && nohang && nonblock && result == 0);
    reach(wait_rc == 0 && !nohang && !nonblock && result == 0);
    reach(wait_rc == 0 && nohang && !nonblock && result == 0);
    reach(with_rusage);
    reach(!with_rusage);
    return 0;
}
