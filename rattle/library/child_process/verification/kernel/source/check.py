#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check selected upstream Linux v6.8 pidfd functions under explicit contracts."""
import argparse
import base64
import json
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
    ('exit', 'static long kernel_waitid('),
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


def source_ranges(files):
    """Return exact unchanged bodies plus auditable source coordinates."""
    ranges = []
    for name, prefix in FUNCTIONS:
        source = files[name]
        if source.count('\n' + prefix) != 1:
            raise SystemExit('Review function extraction for ' + prefix)
        start = source.index('\n' + prefix) + 1
        end = source.index('\n}', start) + 2
        body = source[start:end]
        match = re.match(r'SYSCALL_DEFINE[0-9]+\(([^,]+),', prefix)
        function = match.group(1) if match else prefix.split('(')[0].split()[-1].lstrip('*')
        first = source.count('\n', 0, start) + 1
        last = source.count('\n', 0, end) + 1
        ranges.append({
            'path': 'kernel/' + name + '.c', 'function': function,
            'start_line': first, 'end_line': last, 'lines': last - first + 1,
            'sha256': sha256(body.encode()).hexdigest(), 'body': body,
        })
    return ranges


def assemble(files):
    blocks = [(HERE / 'model.h').read_text()]
    blocks.extend(item['body'] for item in source_ranges(files))
    blocks.append((HERE / 'entry.c').read_text())
    return '\n\n'.join(blocks)


def verify(program, output):
    output.mkdir(parents=True, exist_ok=True)
    flags = ['--unwinding-assertions', '--pointer-check', '--bounds-check',
             '--signed-overflow-check', '--unsigned-overflow-check',
             '--pointer-overflow-check']
    queries = []
    controls = []

    def run(label, code, function, options, expect=0):
        path = output / (label + '.c')
        path.write_text(code)
        command = ['cbmc', path.name, '--c11', '--function', function,
                   '--drop-unused-functions', '--slice-formula'] + options
        result = subprocess.run(command, cwd=output, text=True, timeout=120,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        (output / (label + '.log')).write_text(result.stdout)
        if result.returncode != expect:
            raise SystemExit(label + ': unexpected exit ' + str(result.returncode) +
                             '\n' + result.stdout[-2500:])
        return result.stdout

    for function, covered in (('main', 10), ('wait_contract', 12)):
        result = run(function, program, function, flags)
        summary = re.search(r'\*\* 0 of ([1-9][0-9]*) failed', result)
        if not summary or 'VERIFICATION SUCCESSFUL' not in result:
            raise SystemExit(result[-1500:])
        reach = run(function + '-coverage', program, function, ['-DREACH', '--cover', 'cover'])
        if f'** {covered} of {covered} covered' not in reach:
            raise SystemExit(reach[-1500:])
        queries.append({'entry': function, 'properties': int(summary.group(1)),
                        'failed': 0, 'coverage_reached': covered,
                        'coverage_goals': covered})
        print(function + ': ' + summary.group(0) + f'; {covered}/{covered} outcomes reached')

    # Mutations affect temporary generated units only, never the pinned sources.
    mutation_cases = (
        ('dispatch-target', 'main', 'kill_pid_info(sig, &kinfo, pid)',
         'kill_pid_info(sig, &kinfo, &replacement)', 'p == &child: FAILURE'),
        ('missing-wait-release', 'main', '\tput_pid(wo.wo_pid);', '\t/* missing release */',
         '!file_refs && pidrefs == 1 && put_pid_calls == before_puts + 1: FAILURE'),
        ('double-wait-release', 'main', '\tput_pid(wo.wo_pid);',
         '\tput_pid(wo.wo_pid);\n\tput_pid(wo.wo_pid);',
         '!file_refs && pidrefs == 1 && put_pid_calls == before_puts + 1: FAILURE'),
        ('wait-target', 'wait_contract', '\tret = do_wait(&wo);',
         '\two.wo_pid = &replacement;\n\tret = do_wait(&wo);', 'wo->wo_pid == &child: FAILURE'),
        ('missing-eagain', 'wait_contract', '\t\tret = -EAGAIN;', '\t\tret = 0;',
         'result == expected: FAILURE'),
        ('spurious-eagain', 'wait_contract',
         '\tif (!ret && !(options & WNOHANG) && (wo.wo_flags & WNOHANG))',
         '\tif (!ret)', 'result == expected: FAILURE'),
        ('lost-prepare-error', 'wait_contract',
         '\tret = kernel_waitid_prepare(&wo, which, upid, infop, options, ru);\n\tif (ret)\n\t\treturn ret;',
         '\tret = kernel_waitid_prepare(&wo, which, upid, infop, options, ru);\n\tif (ret)\n\t\treturn 0;',
         'result == -EINVAL: FAILURE'),
        ('lost-wait-result', 'wait_contract', '\tput_pid(wo.wo_pid);\n\treturn ret;',
         '\tput_pid(wo.wo_pid);\n\treturn 0;', 'result == expected: FAILURE'),
    )
    for label, function, old, new, failure in mutation_cases:
        if program.count(old) != 1:
            raise SystemExit('Unexpected mutation site: ' + label)
        mutant = run('fault-' + label, program.replace(old, new), function, flags, expect=10)
        if failure not in mutant or 'VERIFICATION FAILED' not in mutant:
            raise SystemExit(label + ': expected assertion not observed\n' + mutant[-1500:])
        controls.append({'name': label, 'entry': function, 'detected': True,
                         'expected_failure': failure})
        print('PASS: ' + label + ' detected')
    return {'queries': queries, 'negative_controls': controls}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--linux', type=Path, help='existing Linux v6.8 source tree')
    group.add_argument('--fetch', action='store_true', help='fetch four hash-pinned sources')
    parser.add_argument('--output', type=Path, help='keep generated units, logs and summary here')
    args = parser.parse_args()
    files = read_sources(args.linux)
    ranges = source_ranges(files)
    src = assemble(files)
    version = subprocess.check_output(['cbmc', '--version'], text=True).strip()
    print('Linux', COMMIT, len(FUNCTIONS), 'functions')
    print('CBMC', version)

    def check_and_record(output):
        results = verify(src, output)
        results.update({
            'linux_commit': COMMIT, 'cbmc_version': version,
            'source_files': {'kernel/' + name + '.c': digest for name, digest in SOURCES.items()},
            'source_ranges': [{key: value for key, value in item.items() if key != 'body'}
                              for item in ranges],
            'selected_function_count': len(ranges),
            'selected_source_range_lines': sum(item['lines'] for item in ranges),
            'pinned_input_file_lines': sum(len(text.splitlines()) for text in files.values()),
            'generated_program_sha256': sha256(src.encode()).hexdigest(),
            'harness_files': {name: sha256((HERE / name).read_bytes()).hexdigest()
                              for name in ('check.py', 'model.h', 'entry.c')},
            'boundary': 'Selected upstream Linux source bodies under explicit sequential '
                        'lower-level contracts; not the deployed distribution kernel, '
                        'do_wait implementation, scheduler, concurrency or signal delivery.',
            'property_count_note': 'The two entry queries overlap; their property counts '
                                   'are per-query obligations, not unique kernel properties.',
        })
        (output / 'summary.json').write_text(json.dumps(results, indent=2) + '\n')
        return results

    if args.output:
        check_and_record(args.output.resolve())
        print('Evidence:', args.output.resolve())
    else:
        with tempfile.TemporaryDirectory() as temp:
            check_and_record(Path(temp))


if __name__ == '__main__':
    main()
