#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Optional Linux conformance checks, separate from finite-state verification."""
import os
import platform
import signal
import subprocess
import sys
import time


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def observe(kind, ident, timeout=5):
    until = time.monotonic() + timeout
    while True:
        result = os.waitid(kind, ident, os.WEXITED | os.WNOHANG | os.WNOWAIT)
        if result is not None or timeout == 0:
            return result
        if time.monotonic() >= until:
            raise TimeoutError('missing child exit')
        time.sleep(0.005)


def check(late):
    # The child waits on a private pipe until the parent closes its write end.
    program = 'import os; os.read(0, 1); os._exit(37)'
    with subprocess.Popen([sys.executable, '-I', '-S', '-B', '-c', program],
                          stdin=subprocess.PIPE, env={}, close_fds=True) as child:
        fd = None
        try:
            if not late:
                fd = os.pidfd_open(child.pid, 0)
                require(observe(os.P_PIDFD, fd, 0) is None, 'premature exit')
                signal.pidfd_send_signal(fd, 0)
            child.stdin.close()
            if late:
                require(observe(os.P_PID, child.pid).si_pid == child.pid, 'wrong PID')
                fd = os.pidfd_open(child.pid, 0)
            for _ in range(2):
                status = observe(os.P_PIDFD, fd)
                require((status.si_pid, status.si_code, status.si_status) ==
                        (child.pid, os.CLD_EXITED, 37), 'wrong waitid observation')
            require(child.wait(timeout=5) == 37, 'waitid consumed the status')
            try:
                observe(os.P_PIDFD, fd, 0)
            except ChildProcessError:
                pass
            else:
                raise RuntimeError('waitid did not report ECHILD after reap')
            try:
                signal.pidfd_send_signal(fd, 0)
            except ProcessLookupError:
                pass
            else:
                raise RuntimeError('expected ESRCH after reap')
        finally:
            child.stdin.close()
            if fd is not None:
                os.close(fd)
        print('PASS', 'open after exit' if late else 'open while running')


if __name__ == '__main__':
    print(platform.system(), platform.release(), platform.machine())
    require(signal.getsignal(signal.SIGCHLD) == signal.SIG_DFL, 'requires default SIGCHLD')
    require((os.P_PIDFD, os.WEXITED, os.WNOHANG, os.WNOWAIT) == (3, 4, 1, 0x1000000),
            'unexpected Linux wait constants')
    check(False)
    check(True)
