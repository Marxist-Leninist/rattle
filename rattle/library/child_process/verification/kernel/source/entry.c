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
    struct wait_opts wo;
    struct waitid_info observation;
    int mode = WEXITED | WNOHANG | WNOWAIT;
    int rc = kernel_waitid_prepare(&wo, P_PIDFD, fd, &observation, mode, NULL);
    check(rc == 0 && wo.wo_pid == &child && wo.wo_type == PIDTYPE_PID);
    check(wo.wo_flags == mode && wo.wo_info == &observation);
    check(!file_refs && pidrefs == 2);
    // Model the reference drop by kernel_waitid after do_wait returns.
    put_pid(wo.wo_pid);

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
