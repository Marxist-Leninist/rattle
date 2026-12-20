#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Unbounded retry safety. No fairness or termination assumption is needed."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
SRC = ROOT.parents[1] / 'linux.c'
HASH = "69a39446eda3df4e14fc53059b2001bb05588e173c7996dc43a1a0a4c2e4cd37"
POLICY = r"""
/*@ assigns errno, policy_rc, handler, policy_flags;
    ensures 0 <= \result <= 4095;
    ensures policy_rc < 0 ==> \result == errno && errno > 0;
    ensures policy_rc == 0 ==> \result ==
         (handler == 0 && (policy_flags & 2) == 0 ? 0 : 95);
*/
"""
OPEN = r"""
/*@ requires pid == expected_pid && pid > 0;
    assigns errno, open_rc;
    ensures -4095 <= \result <= 2147483647;
    ensures \result < 0 ==> open_rc == -1 && \result == -errno && errno != EINTR;
    ensures \result >= 0 ==> \result == open_rc;
*/
"""
WAIT = r"""
/*@ requires pid == expected_pid;
    requires expected_flags == (poll != 0 ? 1 : 0);
    assigns errno, last_word, wait_rc;
    ensures pid <= 0 ==> \result == -22;
    ensures pid > 0 && wait_rc == -1 ==> \result == -errno && errno != EINTR;
    ensures pid > 0 && wait_rc == 0 ==> \result == 0 && poll != 0;
    ensures pid > 0 && wait_rc > 0 && last_word % 128 == 0 ==>
               \result == 1 + last_word/256;
    ensures pid > 0 && wait_rc > 0 && last_word % 128 != 0 ==>
               \result == 256 + last_word%128 && last_word%128 != 127;
    ensures -4095 <= \result <= 382;
*/
"""
STOP = r"""
/*@ requires pid == expected_pid && (pidfd == \null || \valid(pidfd));
    requires seen_fd == -1 && signal_sent == 0;
    requires expected_signal == (force != 0 ? 9 : 15);
    requires pidfd != \null ==> \separated(pidfd, &errno, &open_rc, &seen_fd, &seen_pid,
       &signal_sent, &signal_rc, &expected_signal, &expected_pid, &policy_rc, &handler, &policy_flags);
    ensures 0 <= \result <= 4095;
    ensures pid <= 0 || pidfd == \null ==> \result == EINVAL && signal_sent == 0;
    ensures signal_sent == 1 ==> pidfd != \null && seen_fd == *pidfd && seen_fd >= 0 && seen_pid == 0;
    ensures signal_sent == 1 && signal_rc == 0 ==> \result == 0;
    ensures signal_sent == 1 && signal_rc < 0 ==> errno != EINTR && \result == (errno == ESRCH ? 0 : errno);
    ensures seen_fd >= 0 && seen_pid != 0 ==> signal_sent == 0 && \result == 0;
    ensures seen_fd >= 0 && seen_pid == 0 ==> signal_sent == 1;
*/
"""
RELEASE = r"""
/*@ requires closed == 0 && expected_fd == fd;
    assigns closed;
    ensures closed == (fd >= 0 ? 1 : 0);
*/
"""

def generate():
    data = SRC.read_bytes()
    if hashlib.sha256(data).hexdigest() != HASH:
        raise SystemExit('Review the proof against the updated production source')
    code = data.decode()
    out = [(ROOT / 'contracts.h').read_text()]
    for signature, contract, sites in [
        ('static int child_reaping_policy(', POLICY, []),
        ('static int child_pidfd_open(', OPEN, [
            ('    do {', '/*@ loop assigns fd, errno, open_rc; */')]),
        ('int32_t rt_child_wait(', WAIT, [
            ('    for (;;) {', '/*@ loop assigns errno, last_word, wait_rc; */')]),
        ('int32_t rt_child_stop(', STOP, [
            ('    do {\n        r = waitid', r"""/*@ loop invariant *pidfd >= 0 && seen_fd == -1;
                    loop assigns info.si_pid, r, errno, seen_fd, seen_pid; */"""),
            ('    do {\n        r = (int)syscall', r"""/*@ loop invariant seen_fd == *pidfd && seen_fd >= 0 && seen_pid == 0;
                    loop assigns r, errno, signal_sent, signal_rc; */""")]),
        ('void rt_child_release(', RELEASE, [])
    ]:
        start = code.index(signature)
        section = code[start:code.index('\n}', start) + 2]
        for site, annotation in sites:
            if section.count(site) != 1:
                raise SystemExit('Review loop annotation anchors')
            section = section.replace(site, '    ' + annotation + '\n' + site)
        out.extend([contract, section])
    return '\n'.join(out) + '\n'

if __name__ == '__main__':
    src = generate()
    if '--emit-only' in sys.argv:
        print(src, end='')
        raise SystemExit
    print('linux.c SHA-256', HASH, flush=True)
    with tempfile.TemporaryDirectory() as work:
        Path(work, 'control.c').write_text(src)
        args = ['frama-c', '-machdep', 'x86_64', '-wp', '-wp-rte',
                '-warn-unsigned-overflow', '-wp-prover', 'qed,cvc4,z3',
                '-wp-split', '-wp-timeout', '12', '-wp-par', '3',
                '-wp-report-json', 'wp.json', 'control.c']
        subprocess.run(args, cwd=work, env=dict(os.environ, PWD=work), check=True)
        report = json.loads(Path(work, 'wp.json').read_text())
        stats = report['wp:global']['wp:main']
        if stats.get('total', 0) <= 0 or stats.get('valid') != stats['total']:
            raise SystemExit("Not all obligations proved")
        print("Verified", stats["valid"], "control obligations")
