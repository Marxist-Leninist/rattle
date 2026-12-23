#!/usr/bin/env python3
"""One-shot trusted worker process boundary; not an FFI theorem.

Linux-only prototype. Bound input and captured output, require normal exit,
enforce a monotonic deadline, and communicate bytes without invoking a shell.
"""
import argparse
import os
from pathlib import Path
import selectors
import signal
import subprocess
import sys
import time

MAX_INPUT = 4096
MAX_OUTPUT = 4096
MAX_STDERR = 4096


class WorkerError(RuntimeError):
    pass


def invoke(argv, payload, timeout=2.0):
    if not isinstance(payload, bytes) or len(payload) > MAX_INPUT:
        raise WorkerError("input exceeds 4096-byte protocol")
    if not 0 < timeout <= 60:
        raise WorkerError("timeout must be positive and at most 60 seconds")
    if not argv or not Path(argv[0]).is_absolute():
        raise WorkerError("worker must have an absolute executable path")
    deadline = time.monotonic() + timeout
    proc = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, start_new_session=True, shell=False,
                            env={"PATH":os.defpath, "LANG":"C", "LC_ALL":"C"})
    received = bytearray()
    errors = bytearray()
    sent = 0
    with selectors.DefaultSelector() as sel:
        try:
            for stream, mode in ((proc.stdin, selectors.EVENT_WRITE),
                                 (proc.stdout, selectors.EVENT_READ),
                                 (proc.stderr, selectors.EVENT_READ)):
                os.set_blocking(stream.fileno(), False)
                sel.register(stream, mode)
            while sel.get_map():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise WorkerError("worker deadline exceeded")
                ready = sel.select(remaining)
                if not ready:
                    raise WorkerError("worker deadline exceeded")
                for key, _ in ready:
                    stream = key.fileobj
                    if stream is proc.stdin:
                        try:
                            if sent < len(payload):
                                sent += os.write(stream.fileno(), payload[sent:])
                            if sent == len(payload):
                                sel.unregister(stream)
                                stream.close()
                        except BrokenPipeError as exc:
                            raise WorkerError("worker closed input early") from exc
                        except BlockingIOError:
                            pass
                    else:
                        buf = received if stream is proc.stdout else errors
                        cap = MAX_OUTPUT if stream is proc.stdout else MAX_STDERR
                        try:
                            chunk = os.read(stream.fileno(), cap + 1 - len(buf))
                        except BlockingIOError:
                            continue
                        if not chunk:
                            sel.unregister(stream)
                            stream.close()
                            continue
                        buf.extend(chunk)
                        if len(buf) > cap:
                            raise WorkerError("worker output exceeded limit")
            remaining = max(0, deadline - time.monotonic())
            try:
                code = proc.wait(timeout=remaining)
            except subprocess.TimeoutExpired as exc:
                raise WorkerError("worker deadline exceeded") from exc
            if code != 0:
                raise WorkerError("worker exited with status " + str(code))
            return bytes(received)
        finally:
            # The trusted worker is expected to have no detached descendants.
            # Kill its process group even when leader exited while pipes remained.
            if proc.poll() is None or sel.get_map():
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                stream.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("worker", help="absolute path to a trusted worker executable")
    parser.add_argument("--timeout", default=2, type=float)
    args = parser.parse_args(argv)
    try:
        output = invoke([args.worker], sys.stdin.buffer.read(MAX_INPUT + 1), args.timeout)
        sys.stdout.buffer.write(output)
        return 0
    except (WorkerError, OSError, ValueError) as exc:
        print("worker: " + str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
