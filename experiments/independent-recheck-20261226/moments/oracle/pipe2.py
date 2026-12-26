#!/usr/bin/env python3
"""Run the theorem stage (through the gate) on each named mutant; never stops on failure."""
import json, sys, re
from pathlib import Path
import pipe
W = pipe.W; mut = W / 'mut'
job = sys.argv[1]; names = sys.argv[2].split(',')
results = W / f'results_{job}.jsonl'
for name in names:
    c = pipe.cmds(name, 'finite_moments')
    row = pipe.gated(job, 'theorem_' + name, c['theorem'], mut, W / f'gatedrows_{job}.jsonl')
    log = (pipe.LOGS / row['log']).read_text(errors='replace')
    body = [l for l in log.splitlines() if not l.startswith('GATE:') and not l.startswith('TIMEV')]
    err = [l for l in body if l.startswith('error')]
    goal = [l.strip() for l in body if re.match(r'\s*goal ', l)]
    out = {'name': name, 'rc': row['rc'], 'time': row['time'], 'theorem_emitted': (mut / (name + '.theorem')).exists(),
           'errors': err[:3], 'goals': [g[:260] for g in goal[:3]], 'found': [l for l in body if l.startswith('found ')][:1], 'log': row['log']}
    open(results, 'a').write(json.dumps(out, ensure_ascii=False) + '\n')
open(results, 'a').write(json.dumps({'job': job, 'DONE': True}) + '\n')
