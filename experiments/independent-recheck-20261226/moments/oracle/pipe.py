#!/usr/bin/env python3
"""Independent recheck driver: every compiler call goes through gated.sh. Flags are those of the lane recipe build.py."""
import json, os, subprocess, sys, time, hashlib
from pathlib import Path
R = Path('<work>'); GATE = str(R / 'gated.sh')
W = R / 'moments'; LOGS = W / 'logs'
home = Path('<toolchain>'); r = home / 'rattle-cdylib'
profile = Path('<logic-profile>/profile.json')
logic_root = Path('<closure>')
core = home / 'dblock_proved'; host = home / 'repo/rattle/logic/linux/host/src'
logic = ['--checked-logic', logic_root / 'vchk_fresh', '--logic-hashes', logic_root / 'verdict.hashes']
for n, folder in json.loads(profile.read_text())['logic']: logic += ['--logic', n + '=' + folder]
logic += ['--logic', f'RattleLinuxHost={host}']
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def cmds(N, crate):
    unit = ['--threads', '1', '--crate-name', crate, '--library-crates', 'core']
    interface = ['--interface', core / 'core.rti']
    theory = [*unit, *interface, '--contracts', core / 'core.contracts', *logic, '--antt', 'Lib.antt=Lib.antt']
    verdict = [r, 'verdict', '-O3', '--no-fallback', *unit, *logic]
    return {
        'theorem': [r, 'theorem', *theory, '--output', N + '.theorem', N + '.rt'],
        'typing': [r, 'typing', *theory, '--output', N + '.typing', N + '.theorem'],
        'verdict': [*verdict, '--output', N + '.elf', core / 'core.theorem', N + '.theorem'],
        'bodies': [r, 'bodies', *unit, *interface, '--codegen-interface', core / 'core.rtc', '--output', N + '.rtb', N + '.rt'],
        'object': [r, 'object', '-O3', '--no-fallback', *unit, '--output', N + '.rto', N + '.rtb'],
        'imports': [r, 'imports', '--library', '--crate-name', crate, '--output', N + '.o', core / 'core.rto', N + '.rto'],
        'sharedverdict': [*verdict, '--image', 'base.so', '--output', N + '.so', core / 'core.theorem', N + '.theorem'],
    }
def gated(tag, stage, cmd, cwd, results, tmo=600):
    log = LOGS / f'{tag}_{stage}.log'
    k = 0
    while log.exists():
        k += 1; log = LOGS / f'{tag}_{stage}.retry{k}.log'
    full = [GATE, str(log), '/usr/bin/time', '-f', 'TIMEV real=%e user=%U sys=%S maxrss_kib=%M', 'timeout', str(tmo)] + [str(c) for c in cmd]
    t0 = time.monotonic()
    p = subprocess.run(full, cwd=str(cwd), text=True, capture_output=True)
    wall = round(time.monotonic() - t0, 2)
    txt = log.read_text(errors='replace') if log.exists() else ''
    tv = [l for l in txt.splitlines() if l.startswith('TIMEV ')]
    row = {'tag': tag, 'stage': stage, 'rc': p.returncode, 'wall_incl_gate_wait_s': wall, 'time': tv[-1] if tv else None, 'log': log.name, 'log_bytes': len(txt)}
    with open(results, 'a') as f: f.write(json.dumps(row) + '\n')
    return row
if __name__ == '__main__':
    job = sys.argv[1]; cwd = Path(sys.argv[2]); N = sys.argv[3]; crate = sys.argv[4]; stages = sys.argv[5].split(','); tag = sys.argv[6]
    results = W / f'results_{job}.jsonl'
    c = cmds(N, crate)
    for st in stages:
        if st == 'help':
            row = gated(tag, 'help', [r, '--help'], cwd, results, 60)
        elif st.startswith('help_'):
            row = gated(tag, st, [r, st[5:], '--help'], cwd, results, 60)
        elif st == 'execute':
            t0 = time.monotonic(); p = subprocess.run(['nice', '-n', '19', 'timeout', '10', './' + N + '.elf'], cwd=str(cwd), capture_output=True, text=True)
            row = {'tag': tag, 'stage': 'execute', 'rc': p.returncode, 'seconds': round(time.monotonic() - t0, 4), 'stdout': p.stdout[-300:], 'stderr': p.stderr[-300:]}
            open(results, 'a').write(json.dumps(row) + '\n')
        elif st == 'sharedbase':
            t0 = time.monotonic(); p = subprocess.run(['nice', '-n', '19', 'cc', '-shared', '-Wl,-z,nodelete', N + '.o', '-pthread', '-o', 'base.so'], cwd=str(cwd), capture_output=True, text=True)
            row = {'tag': tag, 'stage': 'sharedbase', 'rc': p.returncode, 'seconds': round(time.monotonic() - t0, 4), 'stderr': p.stderr[-300:]}
            open(results, 'a').write(json.dumps(row) + '\n')
        else:
            row = gated(tag, st, c[st], cwd, results)
        if row['rc'] != 0 and not st.startswith('help') and len(sys.argv) < 8:
            open(results, 'a').write(json.dumps({'tag': tag, 'stopped_after': st, 'rc': row['rc']}) + '\n'); break
    open(results, 'a').write(json.dumps({'tag': tag, 'job': job, 'DONE': True}) + '\n')
