#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Bound one process group and retain sampled RSS/AS plus wait-accounted peak RSS."""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import signal
import subprocess
import sys
import time

GIB = 1024 ** 3


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + '\n')


def memory():
    fields = {}
    for line in Path('/proc/meminfo').read_text().splitlines():
        name, value = line.split(':', 1)
        if name in ('MemTotal', 'MemAvailable'):
            fields[name] = int(value.split()[0]) * 1024
    # Respect a finite cgroup-v2 budget as well as the host's available memory.
    for line in Path('/proc/self/cgroup').read_text().splitlines():
        if line.startswith('0::'):
            rel = line[3:].lstrip('/')
            for root in (Path('/sys/fs/cgroup') / rel, Path('/sys/fs/cgroup')):
                try:
                    limit = (root / 'memory.max').read_text().strip()
                    used = int((root / 'memory.current').read_text())
                except (OSError, ValueError):
                    continue
                if limit.isdecimal():
                    fields['cgroup_limit'] = int(limit)
                    fields['MemAvailable'] = min(fields['MemAvailable'], max(0, int(limit) - used))
                break
            break
    return fields


def group_memory(pgid):
    totals = {'rss_bytes': 0, 'as_bytes': 0, 'largest_hwm_bytes': 0, 'largest_vmpeak_bytes': 0, 'pids': []}
    for path in Path('/proc').iterdir():
        if not path.name.isdecimal():
            continue
        try:
            stat = (path / 'stat').read_text().rsplit(')', 1)[1].split()
            if int(stat[2]) != pgid:
                continue
            values = {}
            for line in (path / 'status').read_text().splitlines():
                name, _, value = line.partition(':')
                if name in ('VmRSS', 'VmSize', 'VmHWM', 'VmPeak'):
                    values[name] = int(value.split()[0]) * 1024
            totals['pids'].append(int(path.name))
            totals['rss_bytes'] += values.get('VmRSS', 0)
            totals['as_bytes'] += values.get('VmSize', 0)
            totals['largest_hwm_bytes'] = max(totals['largest_hwm_bytes'], values.get('VmHWM', 0))
            totals['largest_vmpeak_bytes'] = max(totals['largest_vmpeak_bytes'], values.get('VmPeak', 0))
        except (OSError, ValueError, IndexError):
            continue  # A process can exit between /proc observations.
    return totals


def stop(process):
    if process.returncode is not None:
        return process.returncode
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    deadline = time.monotonic() + 1
    while time.monotonic() < deadline:
        # Hold the owned leader unreaped through the final group signal.
        if os.waitid(os.P_PID, process.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None:
            break
        time.sleep(0.01)
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    return process.wait(timeout=3)


def last_phase(path, previous):
    """Read bounded diagnostic tail; observations can lag or straddle an RSS sample."""
    try:
        with path.open('rb') as reader:
            end = reader.seek(0, 2)
            reader.seek(max(0, end - 16384))
            tail = reader.read(16384)
    except OSError:
        return previous
    prefix = b'[rattle-phase] '
    for line in tail.split(b'\n')[:-1]:
        if line.startswith(prefix):
            label = line[len(prefix):]
            if 0 < len(label) <= 64 and all(97 <= c <= 122 or 48 <= c <= 57 or c in b':-_' for c in label):
                previous = label.decode('ascii')
    return previous


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='mode', required=True)
    init = sub.add_parser('init')
    init.add_argument('path', type=Path)
    run = sub.add_parser('run')
    run.add_argument('--limits', type=Path, required=True)
    run.add_argument('--prefix', type=Path, required=True)
    run.add_argument('--timeout', type=int, required=True)
    run.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.mode == 'init':
        observed = memory()
        if observed['MemAvailable'] < 4 * GIB:
            raise RuntimeError('Fewer than 4 GiB available; do not start this build')
        limits = {'rss_group_limit_bytes': min(12 * GIB, observed['MemAvailable'] - GIB),
                  'per_process_address_space_limit_bytes': 32 * GIB,
                  'free_memory_floor_bytes': GIB, 'free_disk_floor_bytes': GIB,
                  'poll_seconds': 0.05, 'initial_memory': observed,
                  'scope': 'sampled process-group RSS; AS is a per-process rlimit; shared pages can be counted twice'}
        dump(args.path, limits)
        return 0
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    if not command or args.timeout <= 0:
        raise ValueError('A command and positive timeout are required')
    limits = json.loads(args.limits.read_text())
    prefix = args.prefix.resolve()
    prefix.parent.mkdir(parents=True, exist_ok=True)
    for suffix in ('.command.json', '.metrics.json', '.log', '.samples.jsonl'):
        if Path(str(prefix) + suffix).exists():
            raise RuntimeError('Refusing to overwrite earlier measurements')
    dump(str(prefix) + '.command.json', command)
    row = {'status': 'running', 'command': command, 'limits': limits,
           'supervisor_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
           'sampled_peak_group_rss_bytes': 0, 'sampled_peak_group_as_bytes': 0,
           'largest_sampled_hwm_bytes': 0, 'largest_sampled_vmpeak_bytes': 0,
           'returncode': None, 'stop_reason': None}
    expected_parent = os.getpid()
    libc = ctypes.CDLL(None, use_errno=True)
    libc.prctl.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong]
    libc.prctl.restype = ctypes.c_int
    def child_limits():
        if libc.prctl(1, signal.SIGKILL, 0, 0, 0) != 0:
            raise OSError(ctypes.get_errno(), 'PR_SET_PDEATHSIG failed')
        actual = ctypes.c_int()
        if libc.prctl(2, ctypes.addressof(actual), 0, 0, 0) != 0 or actual.value != signal.SIGKILL:
            raise RuntimeError('PR_GET_PDEATHSIG did not confirm SIGKILL')
        if os.getppid() != expected_parent:
            os.kill(os.getpid(), signal.SIGKILL)
        cap = limits['per_process_address_space_limit_bytes']
        resource.setrlimit(resource.RLIMIT_AS, (cap, cap))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    def interrupted(signum, frame):
        raise RuntimeError('Supervisor interrupted by signal ' + str(signum))
    signal.signal(signal.SIGTERM, interrupted)
    process = None
    start = time.monotonic()
    try:
        with Path(str(prefix) + '.log').open('w') as log, Path(str(prefix) + '.samples.jsonl').open('w') as samples:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=True, preexec_fn=child_limits)
            last_sample = -1.0
            while os.waitid(os.P_PID, process.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is None:
                elapsed = time.monotonic() - start
                sample = group_memory(process.pid)
                row['last_observed_phase'] = last_phase(Path(str(prefix) + '.log'), row.get('last_observed_phase'))
                sample['phase'] = row['last_observed_phase']
                available = memory()['MemAvailable']
                free_disk = shutil.disk_usage(prefix.parent).free
                row['sampled_peak_group_rss_bytes'] = max(row['sampled_peak_group_rss_bytes'], sample['rss_bytes'])
                row['sampled_peak_group_as_bytes'] = max(row['sampled_peak_group_as_bytes'], sample['as_bytes'])
                row['largest_sampled_hwm_bytes'] = max(row['largest_sampled_hwm_bytes'], sample['largest_hwm_bytes'])
                row['largest_sampled_vmpeak_bytes'] = max(row['largest_sampled_vmpeak_bytes'], sample['largest_vmpeak_bytes'])
                if elapsed - last_sample >= 1:
                    samples.write(json.dumps({'seconds': elapsed, 'available_bytes': available,
                                              'disk_free_bytes': free_disk, **sample}) + '\n')
                    samples.flush()
                    last_sample = elapsed
                reason = ('timeout' if elapsed >= args.timeout else
                          'rss_limit' if sample['rss_bytes'] >= limits['rss_group_limit_bytes'] else
                          'free_memory_floor' if available < limits['free_memory_floor_bytes'] else
                          'free_disk_floor' if free_disk < limits['free_disk_floor_bytes'] else None)
                if reason:
                    row['stop_reason'] = reason
                    row['stop_observation'] = {
                        'seconds': elapsed, 'reason': reason, 'phase': sample['phase'],
                        'sampled_group_rss_bytes': sample['rss_bytes'],
                        'sampled_group_as_bytes': sample['as_bytes'],
                    }
                    stop(process)
                    break
                time.sleep(limits['poll_seconds'])
            if process.returncode is None and any(pid != process.pid for pid in group_memory(process.pid)['pids']):
                row['stop_reason'] = row['stop_reason'] or 'descendants_outlived_command'
            row['returncode'] = stop(process)
            row['owned_group_cleanup_before_reap'] = True
            row['checked_parent_death_sigkill_scope'] = 'direct child only; orderly cleanup signals the owned group'
        row['status'] = 'stopped' if row['stop_reason'] else 'completed'
    except BaseException as error:
        if process is not None:
            stop(process)
            row['returncode'] = process.returncode
        row.update(status='supervisor_failed', stop_reason=str(error))
    finally:
        row['seconds'] = time.monotonic() - start
        row['post_cleanup_log_phase'] = last_phase(Path(str(prefix) + '.log'), row.get('last_observed_phase'))
        row['wait_accounted_peak_child_rss_bytes'] = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * 1024
        if row['wait_accounted_peak_child_rss_bytes'] >= limits['rss_group_limit_bytes'] and row['status'] == 'completed':
            row.update(status='completed_above_limit', stop_reason='peak_observed_after_exit')
        dump(str(prefix) + '.metrics.json', row)
        print(json.dumps({'step': str(prefix), 'status': row['status'], 'returncode': row['returncode'], 'seconds': row['seconds']}), flush=True)
    if row['status'] != 'completed':
        return 125
    code = row['returncode']
    return code if code >= 0 else 128 - code


if __name__ == '__main__':
    raise SystemExit(main())
