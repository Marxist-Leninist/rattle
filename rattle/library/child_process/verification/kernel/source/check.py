#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check selected upstream Linux v6.8 pidfd functions under explicit contracts."""
import argparse
import base64
from hashlib import sha256
from pathlib import Path
import re
import subprocess
import tempfile
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
COMMIT = 'e8f897f4afef0031fe618a8e94127a0934896aba'
BASE = 'https://kernel.googlesource.com/pub/scm/linux/kernel/git/torvalds/linux/+/'
SOURCES = {
    'fork': '82e2af227e6f67d64f9c4c20a5c121c59aac575c6cb59da54a9bd16c5eb159e8',
    'exit': 'c7a2878deada686a04be224f8b5185ad022a995a297229ff8b43e8c3b53f2af9',
    'pid': 'b0fa137e20740163864206a921421b3a9f17e0d53790d3a3472677257813515f',
    'signal': '5e1b3e29e38e0aac4e426a3f0ffbaeb3081aae96261f05d62bf93b1634fa4aaa',
}
FUNCTIONS = (
    ('fork', 'struct pid *pidfd_pid('),
    ('fork', 'static int __pidfd_prepare('),
    ('fork', 'int pidfd_prepare('),
    ('pid', 'int pidfd_create('),
    ('pid', 'SYSCALL_DEFINE2(pidfd_open,'),
    ('pid', 'struct pid *pidfd_get_pid('),
    ('exit', 'int kernel_waitid_prepare('),
    ('signal', 'static struct pid *pidfd_to_pid('),
    ('signal', 'SYSCALL_DEFINE4(pidfd_send_signal,'),
)


def read_sources(root):
    files = {}
    for name, digest in SOURCES.items():
        path = 'kernel/' + name + '.c'
        if root is None:
            with urlopen(BASE + COMMIT + '/' + path + '?format=TEXT', timeout=20) as r:
                raw = base64.b64decode(r.read(), validate=True)
        else:
            raw = (root / path).read_bytes()
        if sha256(raw).hexdigest() != digest:
            raise SystemExit('Source digest mismatch for ' + path)
        files[name] = raw.decode()
    return files


def assemble(files):
    blocks = [(HERE / 'model.h').read_text()]
    for name, prefix in FUNCTIONS:
        body = files[name]
        if body.count('\n' + prefix) != 1:
            raise SystemExit('Review function extraction for ' + prefix)
        start = body.index('\n' + prefix) + 1
        end = body.index('\n}', start) + 2
        blocks.append(body[start:end])
    blocks.append((HERE / 'entry.c').read_text())
    return '\n\n'.join(blocks)


def verify(program):
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / 'test.c'
        common = ['cbmc', 'test.c', '--c11', '--function', 'main',
                  '--drop-unused-functions', '--slice-formula']
        flags = ['--unwinding-assertions', '--pointer-check', '--bounds-check',
                 '--signed-overflow-check', '--unsigned-overflow-check',
                 '--pointer-overflow-check']

        def run(code, options, expect=0):
            path.write_text(code)
            result = subprocess.run(common + options, cwd=temp, text=True,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            if result.returncode != expect:
                raise SystemExit(result.stdout[-2500:])
            return result.stdout

        result = run(program, flags)
        summary = re.search(r'\*\* 0 of ([1-9][0-9]*) failed', result)
        if not summary or 'VERIFICATION SUCCESSFUL' not in result:
            raise SystemExit(result[-1500:])
        print(summary.group(0))
        reach = run(program, ['-DREACH', '--cover', 'cover'])
        if '** 10 of 10 covered' not in reach:
            raise SystemExit(reach[-1500:])
        print('10/10 outcomes reached')
        old = 'kill_pid_info(sig, &kinfo, pid)'
        if program.count(old) != 1:
            raise SystemExit('Unexpected dispatch site')
        changed = program.replace(old, 'kill_pid_info(sig, &kinfo, &replacement)')
        mutant = run(changed, flags, expect=10)
        if 'p == &child: FAILURE' not in mutant:
            raise SystemExit(mutant[-1500:])
        print('PASS: substituted process at dispatch detected')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--linux', type=Path, help='existing Linux v6.8 source tree')
    group.add_argument('--fetch', action='store_true', help='fetch four hash-pinned sources')
    args = parser.parse_args()
    src = assemble(read_sources(args.linux))
    print('Linux', COMMIT, len(FUNCTIONS), 'functions')
    print('CBMC', subprocess.check_output(['cbmc', '--version'], text=True).strip())
    verify(src)


if __name__ == '__main__':
    main()
