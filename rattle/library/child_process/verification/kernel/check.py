#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Reachability fixed point for the single-owner Linux child protocol."""
from collections import deque
from hashlib import sha256
from pathlib import Path
from typing import NamedTuple
import argparse

SOURCE = '69a39446eda3df4e14fc53059b2001bb05588e173c7996dc43a1a0a4c2e4cd37'
# Relation of the current numeric PID or pidfd slot to the originally spawned child.
EMPTY, ORIGINAL, OTHER = 'empty', 'original', 'other'
LIVE, ZOMBIE, GONE, REUSED = 'live', 'zombie', 'gone', 'reused'
CACHED, LOST, DROPPED = 'cached', 'lost', 'dropped'
TERMINAL = (CACHED, LOST, DROPPED)


class State(NamedTuple):
    pc: str = 'spawn_open'  # Immediately after successful spawn.
    pid: str = LIVE
    fd: str = EMPTY
    opened: int = 0
    closes: int = 0
    reaped: bool = False
    checked: bool = False
    # Used only to detect forbidden repeated operations.
    retired: bool = False


def release(s, end):
    return s._replace(pc=end, closes=s.closes + int(s.fd != EMPTY),
                      fd=EMPTY, checked=False, retired=True)


def step(s, fault):
    """Generate (event, successor). Branches may intentionally share a successor."""
    pc, pid, fd = s.pc, s.pid, s.fd
    move = s._replace
    # Environmental actions can interleave even between a probe and signal.
    if pid == LIVE:
        yield 'exit', move(pid=ZOMBIE)
    if pid == GONE:
        yield 'reuse number for another child', move(pid=REUSED)
    if fault == 'external reaper' and pid == ZOMBIE:
        yield 'reap elsewhere', move(pid=GONE)
    if fault == 'slot replacement' and pc == 'send' and fd == ORIGINAL:
        yield 'replace descriptor after probe', move(fd=OTHER)

    if pc in ('spawn_open', 'retry_open'):
        yield 'open interrupted', s
        yield 'open error', move(pc='ready')
        if pc == 'retry_open':
            yield 'open or policy ECHILD', release(s, LOST)
        if pid != GONE:
            # Open takes a reference to the *current* process for that PID.
            target = OTHER if pid == REUSED else ORIGINAL
            yield 'pidfd_open', move(pc='probe' if pc == 'retry_open' else 'ready',
                                     fd=target, opened=s.opened + 1)
    elif pc == 'ready':
        for kind in ('wait', 'stop', 'drop'):
            yield 'request ' + kind, move(pc=kind)
    elif pc in ('wait', 'stop', 'drop'):
        end = DROPPED if pc == 'drop' else CACHED
        idle = release(s, DROPPED) if pc == 'drop' else move(pc='ready')
        yield 'wait interrupted or nonterminal', s
        yield 'wait error', idle
        yield 'wait ECHILD', release(s, DROPPED if pc == 'drop' else LOST)
        if pid == ZOMBIE:
            yield 'wait consumes status', release(move(pid=GONE, reaped=True), end)
        if pid in (LIVE, REUSED):
            if pc == 'stop':
                yield 'stop poll running', move(pc='probe' if fd != EMPTY else 'retry_open')
            else:
                yield 'poll running', idle
    elif pc == 'probe':
        yield 'waitid interrupted', s
        yield 'waitid error', move(pc='ready')
        yield 'waitid ECHILD', release(s, LOST)
        if fd == ORIGINAL and pid == ZOMBIE:
            after = GONE if fault == 'reaping probe' else ZOMBIE
            yield 'waitid observes exit', move(pc='ready', pid=after)
        if fd == OTHER or (fd == ORIGINAL and pid == LIVE):
            yield 'waitid running', move(pc='send', checked=True)
    elif pc == 'send':
        # This edge records an attempt, including an error or a racing exit.
        yield 'signal interrupted', s
        yield 'signal ECHILD', release(s, LOST)
        yield 'signal success or other error', move(pc='ready', checked=False)
    elif pc in (CACHED, LOST):
        yield 'cached status or permanent error', s
        yield 'drop inert handle', release(s, DROPPED)
        if fault == 'forget retirement':
            yield 'reuse retired handle', move(pc='wait')
        if fault == 'retry close' and s.closes:
            yield 'retry close after slot reuse', move(closes=s.closes + 1)
    elif pc != DROPPED:
        raise ValueError(pc)


def properties(s):
    """Predicates on reachable states including every syscall's call site."""
    if s.pc == 'send':
        yield 'signal identity', s.fd == ORIGINAL
        yield 'probe before signal', s.checked
    if s.pc in ('spawn_open', 'retry_open', 'wait', 'stop', 'drop'):
        yield 'numeric PID still owned', s.pid in (LIVE, ZOMBIE)
    if s.pc == 'probe':
        yield 'probe identity', s.fd == ORIGINAL
    yield 'close at most once', 0 <= s.closes <= s.opened <= 1
    yield 'descriptor accounting', s.opened - s.closes == int(s.fd != EMPTY)
    yield 'terminal release', s.pc not in TERMINAL or s.fd == EMPTY
    yield 'no authority after retirement', not s.retired or s.pc in TERMINAL
    yield 'no second reap', not s.reaped or s.pc in (CACHED, DROPPED)
    yield 'status cache follows reap', s.pc != CACHED or s.reaped
    yield 'no lost status from probe', s.pc in TERMINAL or s.pid in (LIVE, ZOMBIE)


def explore(fault=None, target=None):
    # Each enqueued state is reachable. Exhausting the queue proves that the
    # visited set contains the initial state and is closed under every edge.
    start = State()
    work = deque([start])
    paths = {start: ()}
    events = set()
    edges = 0
    while work:
        s = work.popleft()
        for prop, valid in properties(s):
            if not valid and (target is None or prop == target):
                if fault is not None:
                    return paths[s]
                raise RuntimeError((prop, paths[s], s))
        successors = list(step(s, fault))
        if not successors and s.pc != DROPPED:
            raise RuntimeError(('stuck', s))
        for label, t in successors:
            edges += 1
            events.add(label)
            if t not in paths:
                paths[t] = paths[s] + (label,)
                work.append(t)
    if fault is not None:
        raise RuntimeError(('undetected mutation', fault))
    required = {'wait consumes status', 'signal interrupted', 'waitid observes exit',
                'signal ECHILD', 'wait ECHILD', 'reuse number for another child'}
    if not required <= events:
        raise RuntimeError(('missing events', required - events))
    # Extra reachability obligations prevent a vacuous result.
    for label, predicate in (
        ('exit after probe', lambda s: s.pc == 'send' and s.pid == ZOMBIE),
        ('retry after open failure', lambda s: s.pc == 'retry_open'),
        ('reuse after reap', lambda s: s.pc == CACHED and s.pid == REUSED),
        ('lost ownership with prior fd', lambda s: s.pc == LOST and s.closes == 1),
        ('drop can leave a zombie', lambda s: s.pc == DROPPED and s.pid == ZOMBIE),
    ):
        if not any(map(predicate, paths)):
            raise RuntimeError(('no witness', label))
    print('Closed reachable set:', len(paths), 'states,', edges, 'labelled transitions')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, nargs='?',
                        default=Path(__file__).resolve().parents[2] / 'linux.c')
    path = parser.parse_args().source
    if sha256(path.read_bytes()).hexdigest() != SOURCE:
        raise SystemExit('Review the model against the changed C bridge')
    print('linux.c SHA-256', SOURCE)
    explore()
    for fault, prop in (('external reaper', 'signal identity'),
                        ('slot replacement', 'signal identity'),
                        ('reaping probe', 'no lost status from probe'),
                        ('forget retirement', 'no authority after retirement'),
                        ('retry close', 'close at most once')):
        print(fault, '->', prop, 'violated by', ' / '.join(explore(fault, prop)))
    print('PASS: closed under all transitions, five negative controls detected')


if __name__ == '__main__':
    main()
