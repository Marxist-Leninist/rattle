# SPDX-License-Identifier: Apache-2.0
"""Annotations only. No handwritten replacement for a production function."""
FUNCTIONS = (
    "child_reaping_policy", "child_pidfd_open",
    "rt_child_wait", "rt_child_stop", "rt_child_release",
)
OBSERVATIONS = (
    "os_errno", "obs_open_result", "obs_open_errno",
    "obs_wait_seen", "obs_wait_result", "obs_wait_fd", "obs_confirmed", "obs_live",
    "obs_send_seen", "obs_send_result", "obs_send_errno", "obs_send_fd",
    "obs_send_signal", "obs_close_calls", "obs_close_fd", "obs_waitpid_seen",
    "obs_waitpid_result", "obs_waitpid_errno", "obs_waitpid_status",
)
CONTRACTS = {
"child_reaping_policy": r"""/*@
    assigns os_errno;
    ensures 0 <= \result <= 4095;
*/""",
"child_pidfd_open": r"""/*@
    requires pid > 0;
    assigns os_errno, obs_open_result, obs_open_errno;
    ensures -4095 <= \result <= INT_MAX;
    ensures \result >= 0 ==> \result == obs_open_result;
    ensures \result < 0 ==> \result == -obs_open_errno;
    ensures \result < 0 ==> obs_open_errno != EINTR;
*/""",
"rt_child_wait": r"""/*@
    requires obs_waitpid_seen == 0;
    assigns os_errno, obs_waitpid_seen, obs_waitpid_result,
            obs_waitpid_errno, obs_waitpid_status;
    ensures -4095 <= \result <= 383;
    ensures pid <= 0 ==> \result == -EINVAL && obs_waitpid_seen == 0;
    ensures pid > 0 ==> obs_waitpid_seen == 1;
    ensures pid > 0 && \result < 0 ==>
        \result == -obs_waitpid_errno && obs_waitpid_errno != EINTR;
    ensures \result == 0 ==> obs_waitpid_result == 0 && poll != 0;
    ensures 1 <= \result <= 256 ==>
        WIFEXITED(obs_waitpid_status) &&
        \result == 1 + WEXITSTATUS(obs_waitpid_status);
    ensures \result > 256 ==>
        WIFSIGNALED(obs_waitpid_status) &&
        \result == 256 + WTERMSIG(obs_waitpid_status);
*/""",
"rt_child_stop": r"""/*@
    requires obs_wait_seen == 0 && obs_send_seen == 0;
    requires obs_confirmed == 0 && obs_live == 0;
    requires pidfd == \null || \separated(pidfd + (..), OBSERVATION_ADDRESSES);
    behavior bad:
        assumes pid <= 0 || pidfd == \null;
        assigns \nothing;
        ensures \result == EINVAL;
    behavior good:
        assumes pid > 0 && pidfd != \null;
        requires \valid(pidfd);
        requires \separated(pidfd, OBSERVATION_ADDRESSES);
        assigns *pidfd, os_errno, obs_open_result, obs_open_errno,
                obs_wait_seen, obs_wait_result, obs_wait_fd, obs_confirmed, obs_live,
                obs_send_seen, obs_send_result, obs_send_errno,
                obs_send_fd, obs_send_signal;
        ensures 0 <= \result <= 4095;
        ensures \old(*pidfd) >= 0 ==> *pidfd == \old(*pidfd);
        ensures obs_send_seen == 1 ==>
            obs_confirmed == 1 && obs_live == 1 &&
            obs_send_fd == *pidfd &&
            obs_send_signal == (force ? SIGKILL : SIGTERM);
        ensures obs_wait_seen == 1 && obs_wait_result < 0 ==>
            obs_send_seen == 0 && \result == os_errno;
        ensures obs_wait_seen == 1 && obs_wait_result == 0 && obs_live == 0 ==>
            obs_send_seen == 0 && \result == 0;
        ensures obs_send_seen == 1 ==>
            \result == (obs_send_result < 0 && obs_send_errno != ESRCH ?
                         obs_send_errno : 0);
        ensures obs_send_seen == 1 ==> obs_send_errno != EINTR;
    complete behaviors;
    disjoint behaviors;
*/""".replace("OBSERVATION_ADDRESSES", ", ".join("&"+n for n in OBSERVATIONS)),
"rt_child_release": r"""/*@
    requires obs_close_calls == 0;
    assigns os_errno, obs_close_calls, obs_close_fd;
    ensures fd < 0 ==> obs_close_calls == 0;
    ensures fd >= 0 ==> obs_close_calls == 1 && obs_close_fd == fd;
*/""",
}
LOOPS = {
"child_pidfd_open": [
    ("    do {", r"""/*@
    loop assigns fd, os_errno, obs_open_result, obs_open_errno;
*/""")],
"rt_child_wait": [
    ("    for (;;) {", r"""/*@
    loop assigns os_errno, obs_waitpid_seen, obs_waitpid_result,
                 obs_waitpid_errno, obs_waitpid_status;
*/""")],
"rt_child_stop": [
    ("    do {\n        r = waitid", r"""/*@
    loop invariant \valid(pidfd) && 0 <= *pidfd;
    loop invariant obs_send_seen == 0;
    loop assigns r, info, os_errno, obs_wait_seen, obs_wait_result,
                 obs_wait_fd, obs_confirmed, obs_live;
*/"""),
    ("    do {\n        r = (int)syscall", r"""/*@
    loop invariant \valid(pidfd) && 0 <= *pidfd;
    loop invariant confirmed_live_child: obs_confirmed == 1 && obs_live == 1;
    loop invariant obs_wait_fd == *pidfd;
    loop invariant obs_wait_seen == 1 && obs_wait_result == 0;
    loop assigns r, os_errno, obs_send_seen, obs_send_result,
                 obs_send_errno, obs_send_fd, obs_send_signal;
*/""")],
}
MUTATIONS = {
    "close_guard_removed": (
        "rt_child_release", "if (fd >= 0) (void)close(fd);", "(void)close(fd);",
        "rt_child_release_ensures"),
    "confirmation_error_guard_removed": (
        "rt_child_stop", "if (r < 0) return errno;",
        "/* negative control: missing waitid error guard */",
        "confirmed_live_child"),
    "eintr_retry_removed": (
        "child_pidfd_open", "} while (fd < 0 && errno == EINTR);",
        "} while (0);", "child_pidfd_open_ensures"),
}

CUTS = {
"rt_child_wait": [
    ("        if (WIFEXITED(status))", r"""/*@
    assert low_status_range: 0 <= (status & 0x7f) <= 127;
*/
/*@ assert exit_bits_range: 0 <= (status & 0xff00) <= 65280;
*/
/*@ assert exit_status_range: 0 <= WEXITSTATUS(status) <= 255;
*/
/*@ assert checked_signal_partition: wait_signal_partition(status & 0x7f);
*/
/*@ assert checked_exit_byte_range: wait_exit_byte_range(WEXITSTATUS(status));
*/"""),
    ("        if (WIFSIGNALED(status))", r"""/*@
    assert signal_cast_identity: (int32_t)(status & 0x7f) == (status & 0x7f);
*/
/*@ assert signal_high_marker: (status & 0x7f) == 127 ==>
    (signed char)((status & 0x7f) + 1) == -128;
*/
/*@ assert signal_status_range: WIFSIGNALED(status) ==> 1 <= WTERMSIG(status) <= 126;
*/"""),
],
}
MUTATIONS["wait_exit_code_shifted"] = (
    "rt_child_wait", "return 1 + WEXITSTATUS(status);",
    "return 2 + WEXITSTATUS(status);", "rt_child_wait_ensures")

PREAMBLE = r"""/*@
    // For an integer, this interval is exactly the partition
    // bits==0 || (1<=bits<=126) || bits==127.
    predicate wait_signal_partition(integer bits) = 0 <= bits <= 127;
    predicate wait_exit_byte_range(integer code) = 0 <= code <= 255;
*/
"""
