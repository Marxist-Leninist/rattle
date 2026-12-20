#!/usr/bin/env python3
"""Five tiny process-supervisor controls, including passive marker observation."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

GIB = 1024**3
MIB = 1024**2


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    measure = Path(__file__).resolve().with_name('measure.py')
    digest = hashlib.sha256(measure.read_bytes()).hexdigest()
    cases = [
        ('success', "import time;print('[rattle-phase] cli:enter',flush=True);time.sleep(0.2);print('[rattle-phase] theorem:generate',flush=True);time.sleep(1.05)", 4, 256*MIB, 0, 'completed', None),
        ('nonzero', 'raise SystemExit(1)', 4, 256*MIB, 1, 'completed', None),
        ('timeout', "import time,signal\ndef finish(*args):\n print('[rattle-phase] cleanup:term',flush=True);raise SystemExit(0)\nsignal.signal(signal.SIGTERM,finish)\nprint('[rattle-phase] theorem:generate',flush=True)\ntime.sleep(60)", 1, 256*MIB, 125, 'stopped', 'timeout'),
        ('rss_group', 'import os,time;os.fork();b=bytearray(72*1024*1024);time.sleep(60)', 4, 128*MIB, 125, 'stopped', 'rss_limit'),
        ('orphan_group', "import os,signal,time\nr,w=os.pipe()\npid=os.fork()\nif pid:\n os.close(w);os.read(r,1);os._exit(0)\nos.close(r);signal.signal(signal.SIGTERM,signal.SIG_IGN);os.write(w,b'x');os.close(w);time.sleep(60)", 4, 256*MIB, 125, 'stopped', 'descendants_outlived_command'),
    ]
    result = {'scope': 'Process-supervisor tests; no compiler or proof was run',
              'supervisor_sha256': digest, 'controls': [], 'status': 'running'}
    for name, code, seconds, rss, exit_code, status, reason in cases:
        limits = {'rss_group_limit_bytes': rss, 'per_process_address_space_limit_bytes': GIB,
                  'free_memory_floor_bytes': GIB, 'free_disk_floor_bytes': GIB, 'poll_seconds': 0.05,
                  'scope': 'Tiny local control policy; production proof policy remains 4 GiB RSS / 8 GiB AS'}
        policy = a.output / (name + '-limits.json')
        policy.write_text(json.dumps(limits, indent=2) + '\n')
        prefix = a.output / name
        command = [sys.executable, '-B', str(measure), 'run', '--limits', str(policy), '--prefix', str(prefix),
                   '--timeout', str(seconds), '--', sys.executable, '-c', code]
        done = subprocess.run(command, capture_output=True, text=True)
        Path(str(prefix) + '.driver.stdout').write_text(done.stdout)
        Path(str(prefix) + '.driver.stderr').write_text(done.stderr)
        metrics_path = Path(str(prefix) + '.metrics.json')
        if not metrics_path.is_file():
            result['status'] = 'failed'
            result['controls'].append({'name': name, 'passed': False, 'returncode': done.returncode,
                                       'reason': 'Supervisor produced no metrics file', 'stderr': done.stderr})
            (a.output / 'receipt.json').write_text(json.dumps(result, indent=2) + '\n')
            raise RuntimeError('Missing supervisor metrics: ' + name)
        metrics = json.loads(metrics_path.read_text())
        passed = (done.returncode == exit_code and metrics['status'] == status
                  and metrics['stop_reason'] == reason and metrics['supervisor_sha256'] == digest
                  and metrics.get('owned_group_cleanup_before_reap') is True)
        if name == 'success':
            samples = [json.loads(line) for line in Path(str(prefix) + '.samples.jsonl').read_text().splitlines()]
            passed = passed and metrics.get('last_observed_phase') == 'theorem:generate'
            passed = passed and metrics.get('post_cleanup_log_phase') == 'theorem:generate'
            passed = passed and any(row.get('phase') == 'theorem:generate' for row in samples)
        if reason in ('timeout', 'rss_limit'):
            observed = metrics.get('stop_observation', {})
            passed = passed and observed.get('reason') == reason
            if reason == 'timeout':
                passed = passed and observed.get('phase') == 'theorem:generate'
                passed = passed and metrics.get('post_cleanup_log_phase') == 'cleanup:term'
            else:
                passed = passed and observed.get('sampled_group_rss_bytes', 0) >= rss
        result['controls'].append({'name': name, 'passed': bool(passed), 'returncode': done.returncode,
                                   'status': metrics['status'], 'stop_reason': metrics['stop_reason'],
                                   'metrics_sha256': hashlib.sha256(metrics_path.read_bytes()).hexdigest(),
                                   'command': command})
        if not passed:
            result['status'] = 'failed'
            (a.output / 'receipt.json').write_text(json.dumps(result, indent=2) + '\n')
            raise RuntimeError('Control did not meet its exact expectation: ' + name)
    result['status'] = 'passed'
    result['phase_observer_checked'] = 'Success control observed a marker in samples. Timeout control retained the pre-stop phase separately from a different marker emitted by the SIGTERM handler during cleanup.'
    (a.output / 'receipt.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
