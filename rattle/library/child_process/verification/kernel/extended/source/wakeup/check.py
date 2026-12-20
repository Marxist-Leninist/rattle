#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""CBMC checks across Linux signal delivery, scheduler and wait boundary."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
UPSTREAM = 'e8f897f4afef0031fe618a8e94127a0934896aba'
PINS = {
    'kernel/sched/core.c': '3e73572fcaaa2fa05d2622d39ed8eec795f249bdce8330ff5ed864e82959c518',
    'kernel/sched/wait.c': '216e7b2891422e0efdb7113861c8b2be4a302f84115d1b404cd2b80c55f21f60',
    'kernel/signal.c': '5e1b3e29e38e0aac4e426a3f0ffbaeb3081aae96261f05d62bf93b1634fa4aaa',
    'include/linux/sched/signal.h': 'a75bbac9ed66dba7336af437d3ed5ca8c8257e49aa439fdc571b7ff54820ccbf',
    'include/linux/sched.h': 'b6f48ef169fd0ca1c1d20da47836f18bec4120e5def4147dd8043b60963ae494',
    'include/linux/sched/jobctl.h': 'a75580ee0688850fdccdb862f4996e4b355b406d77a63803a34a036d0bea41c6',
    'arch/x86/include/asm/thread_info.h': 'e308116ed6da6429fb181368d6afef996b124431cc87a3898a6c3850a867b988',
}
FUNCTIONS = {
    'include/linux/sched/signal.h': [
        'static inline int task_sigpending(', 'static inline int signal_pending(',
        'static inline int __fatal_signal_pending(', 'static inline int fatal_signal_pending(',
        'static inline int signal_pending_state(', 'static inline void signal_wake_up(',
    ],
    'kernel/sched/core.c': [
        'static __always_inline\nint __task_state_match(',
        'static __always_inline\nbool ttwu_state_match(',
        'static inline void ttwu_do_wakeup(', 'static void\nttwu_do_activate(',
        'static int ttwu_runnable(', 'static void ttwu_queue(',
        'int try_to_wake_up(', 'int wake_up_state(', 'static void __sched notrace __schedule(',
    ],
    'kernel/signal.c': [
        'static inline bool has_pending_signals(', 'static bool recalc_sigpending_tsk(',
        'void signal_wake_up_state(', 'static inline bool wants_signal(',
        'static void complete_signal(', 'static inline bool legacy_queue(',
        'static int __send_signal_locked(',
    ],
    'kernel/sched/wait.c': ['long prepare_to_wait_event('],
}
HARNESS = {'interleaving': 8, 'pending_bits': 4, 'queue_cases': 4, 'saved_state': 3,
           'two_threads': 5, 'publication_order': 3}
MUTANTS = {
    'no_scheduler_fence': ('publication_order', '\n\tsmp_mb__after_spinlock();',
        '\n\t(void)0;', 'sleep_observed || wake_observed'),
    'no_sender_fence': ('publication_order', '\n\t\tsmp_mb__after_spinlock();',
        '\n\t\t(void)0;', 'sleep_observed || wake_observed'),
    'omit_other_threads': ('two_threads', '|| thread_group_empty(p)', '|| true',
        '!!task_sigpending(&sibling) == second'),
    'sleep_despite_pending': ('interleaving', 'if (signal_pending_state(prev_state, prev))',
        'if (0)', 'target.on_rq == wakes'),
    'no_remote_wake': ('interleaving', 'return try_to_wake_up(p, state, 0);',
        'return 0;', 'target.on_rq == wakes'),
    'missing_group_delivery': ('interleaving', 'sigaddset(&pending->signal, sig);',
        '(void)0;', 'group.shared_pending.signal.sig[0] == sigmask(number)'),
    'wrong_killable_mask': ('pending_bits', 'return (state & TASK_INTERRUPTIBLE) || __fatal_signal_pending(p);',
        'return 1;', '!!signal_pending_state(state, &target) == expected'),
    'duplicate_requeued': ('queue_cases', 'if (legacy_queue(pending, sig))',
        'if (0)', '(trace_result == TRACE_SIGNAL_ALREADY_PENDING) == (accept_signal && duplicate)'),
    'saved_state_lost': ('saved_state', 'if (match < 0)', 'if (0)',
        'target.saved_state == (!(old & mode) && (saved & mode) ? TASK_RUNNING : saved)'),
}

def digest(b):
    return sha256(b).hexdigest()

def assemble(linux, headers):
    text = {}
    for name, pin in PINS.items():
        path = (linux if name.startswith('kernel/') else headers) / name
        data = path.read_bytes()
        if digest(data) != pin:
            raise ValueError('Unreviewed input ' + name)
        text[name] = data.decode()
    blocks = [(HERE / 'model.h').read_text()]
    spans = []
    for name, signatures in FUNCTIONS.items():
        source = text[name]
        for prefix in signatures:
            if source.count('\n' + prefix) != 1:
                raise ValueError('Ambiguous signature ' + prefix)
            start = source.index('\n' + prefix) + 1
            end = source.index('\n}', start) + 2
            code = source[start:end]
            blocks.append(code)
            spans.append(dict(file=name, function=prefix.split()[-1].rstrip('('),
                              first_line=source.count('\n', 0, start)+1,
                              last_line=source.count('\n', 0, end)+1,
                              sha256=digest(code.encode())))
    blocks.append((HERE / 'entry.c').read_text())
    return '\n\n'.join(blocks), spans

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--linux', type=Path, required=True)
    parser.add_argument('--headers', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    tool = Path(shutil.which('cbmc')).resolve()
    version = subprocess.check_output([str(tool),'--version'], text=True).strip()
    src, spans = assemble(args.linux,args.headers)
    inputs = {n: digest((HERE / n).read_bytes()) for n in ('entry.c','model.h','check.py')}
    report = dict(upstream=UPSTREAM, ubuntu_headers='6.8.0-107', sources=PINS, functions=spans,
                  cbmc_version=version, cbmc_sha256=digest(tool.read_bytes()), harness_inputs=inputs,
                  unit_sha256=digest(src.encode()), checks={}, failures_detected={})
    flags = ['--unwinding-assertions','--pointer-check','--bounds-check','--signed-overflow-check',
             '--unsigned-overflow-check','--pointer-overflow-check','--undefined-shift-check']
    with tempfile.TemporaryDirectory() as work:
        unit = Path(work) / 'test.c'
        def run(entry, code, suffix, extra, wanted_code):
            unit.write_text(code)
            cmd = [str(tool),'test.c','--c11','--function',entry,'--unwind','4',
                   '--drop-unused-functions','--slice-formula',*extra]
            p = subprocess.run(cmd, cwd=work, text=True, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, timeout=120)
            (out / (suffix+'.log')).write_text(p.stdout)
            if p.returncode != wanted_code or unit.read_text()!=code:
                raise RuntimeError(suffix+' failed; inspect log')
            return p.stdout
        for entry, count in HARNESS.items():
            output = run(entry, src, entry, flags, 0)
            totals = re.search(r'\*\* 0 of ([1-9][0-9]*) failed',output)
            if not totals or 'VERIFICATION SUCCESSFUL' not in output:
                raise RuntimeError('Invalid positive run '+entry)
            reach = run(entry, src, entry+'-cover', ['-DREACH','--cover','cover'], 0)
            if f'** {count} of {count} covered' not in reach:
                raise RuntimeError('Unreached cover goal in '+entry)
            report['checks'][entry] = dict(properties=int(totals[1]), reachable=count)
            print(entry, totals[1], 'properties;', count, 'goals reached',flush=True)
        for name, (entry, old, new, witness) in MUTANTS.items():
            if src.count(old)!=1:
                raise ValueError('Mutation site changed: '+name)
            altered = src.replace(old,new)
            output = run(entry, altered, name, flags, 10)
            if witness+': FAILURE' not in output or 'VERIFICATION FAILED' not in output:
                raise RuntimeError('No specific witness for '+name)
            report['failures_detected'][name] = dict(witness=witness,unit_sha256=digest(altered.encode()))
            print('detected',name,flush=True)
    if (src,spans)!=assemble(args.linux,args.headers) or any(
            digest((HERE / n).read_bytes())!=h for n,h in inputs.items()):
        raise ValueError('Input changed during verification')
    if digest(tool.read_bytes())!=report['cbmc_sha256']:
        raise ValueError('CBMC changed during verification')
    report['logs'] = {p.name:digest(p.read_bytes()) for p in sorted(out.glob('*.log'))}
    (out/'receipt.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__ == '__main__':
    main()
