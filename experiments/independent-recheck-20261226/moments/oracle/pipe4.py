#!/usr/bin/env python3
"""Bracket the address space that the -O3 verdict needs: NAME:KIB pairs, each verdict -O3 --no-fallback through the gate."""
import json, subprocess, sys, hashlib
from pathlib import Path
import pipe
W = pipe.W; B = W / 'build'
unit = ['--threads', '1', '--crate-name', 'finite_moments', '--library-crates', 'core']
job = sys.argv[1]; results = W / f'results_{job}.jsonl'
for spec in sys.argv[2].split(','):
    name, kib = spec.split(':'); out = f'moments_{name}.elf'
    cmd = ['sh', '-c', f'ulimit -v {kib}; exec "$@"', 'sh'] + [str(c) for c in [pipe.r, 'verdict', '-O3', '--no-fallback', *unit, *pipe.logic, '--output', out, pipe.core / 'core.theorem', 'moments.theorem']]
    row = pipe.gated(job, name, cmd, B, W / f'gatedrows_{job}.jsonl')
    log = (pipe.LOGS / row['log']).read_text(errors='replace')
    msgs = [l for l in log.splitlines() if not l.startswith('GATE:') and not l.startswith('TIMEV')]
    elf = B / out; o = {'variant': name, 'vas_kib': int(kib), 'rc': row['rc'], 'time': row['time'], 'messages': [m[:300] for m in msgs[:6]], 'elf': elf.exists()}
    if elf.exists():
        x = subprocess.run(['nice', '-n', '19', 'timeout', '10', str(elf)], capture_output=True)
        o.update({'exec_rc': x.returncode, 'elf_sha256': hashlib.sha256(elf.read_bytes()).hexdigest()})
    open(results, 'a').write(json.dumps(o) + '\n')
open(results, 'a').write(json.dumps({'job': job, 'DONE': True}) + '\n')
