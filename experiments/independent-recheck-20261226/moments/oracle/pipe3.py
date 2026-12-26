#!/usr/bin/env python3
"""Verdict variants on the already proved moments.theorem (all through the gate): address-space cap and flags."""
import json, subprocess, sys, hashlib
from pathlib import Path
import pipe
W = pipe.W; B = W / 'build'; r = pipe.r; core = pipe.core
unit = ['--threads', '1', '--crate-name', 'finite_moments', '--library-crates', 'core']
def verdict(flags, out): return [r, 'verdict', *flags, *unit, *pipe.logic, '--output', out, core / 'core.theorem', 'moments.theorem']
def capped(kib, cmd): return ['sh', '-c', f'ulimit -v {kib}; exec "$@"', 'sh', *[str(c) for c in cmd]]
V = {
 'v4_O3nf': lambda: capped(4194304, verdict(['-O3', '--no-fallback'], 'moments_v4_O3nf.elf')),
 'v4_O3': lambda: capped(4194304, verdict(['-O3'], 'moments_v4_O3.elf')),
 'v4_dev': lambda: capped(4194304, verdict([], 'moments_v4_dev.elf')),
 'v12_dev': lambda: verdict([], 'moments_v12_dev.elf'),
 'v12_O3notes': lambda: verdict(['-O3', '--no-fallback', '--notes'], 'moments_v12_O3notes.elf'),
 'v2_O3nf': lambda: capped(2097152, verdict(['-O3', '--no-fallback'], 'moments_v2_O3nf.elf')),
 'v1_O3': lambda: capped(1048576, verdict(['-O3'], 'moments_v1_O3.elf')),
}
job = sys.argv[1]; results = W / f'results_{job}.jsonl'
for name in sys.argv[2].split(','):
    row = pipe.gated(job, name, V[name](), B, W / f'gatedrows_{job}.jsonl')
    log = (pipe.LOGS / row['log']).read_text(errors='replace')
    msgs = [l for l in log.splitlines() if not l.startswith('GATE:') and not l.startswith('TIMEV')]
    elf = B / ('moments_' + name + '.elf'); o = {'variant': name, 'rc': row['rc'], 'time': row['time'], 'messages': [m[:400] for m in msgs[:12]], 'elf': elf.exists()}
    if elf.exists():
        x = subprocess.run(['nice', '-n', '19', 'timeout', '10', str(elf)], capture_output=True)
        o.update({'exec_rc': x.returncode, 'elf_bytes': elf.stat().st_size, 'elf_sha256': hashlib.sha256(elf.read_bytes()).hexdigest(), 'axioms_sidecar': Path(str(elf) + '.axioms').exists()})
    open(results, 'a').write(json.dumps(o) + '\n')
open(results, 'a').write(json.dumps({'job': job, 'DONE': True}) + '\n')
