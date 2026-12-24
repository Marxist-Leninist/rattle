#!/usr/bin/env python3
"""Run dev-only (seed 9510) 1024-step diagnostic + ablation sweep with 4 polite single-threaded workers."""
import concurrent.futures, json, os, subprocess, sys
from pathlib import Path

ROOT = Path('/var/tmp/agy-rattle-adamw-3seed-fix-20261224')
CANDIDATES = [
    # 0. Exact baseline that blew up in the original run
    ('baseline_const12_wd001', ['--schedule', 'constant', '--lr', '0.012', '--wd', '0.01', '--grad-clip', '0', '--dropout', '0.0', '--label-smooth', '0.0']),
    # 1. Pure LR cosine fixes (like Dot's schedule candidates)
    ('cos_lr006_wd001',        ['--schedule', 'cosine',   '--lr', '0.006', '--wd', '0.01', '--grad-clip', '0', '--dropout', '0.0', '--label-smooth', '0.0']),
    ('cos_lr003_wd001',        ['--schedule', 'cosine',   '--lr', '0.003', '--wd', '0.01', '--grad-clip', '0', '--dropout', '0.0', '--label-smooth', '0.0']),
    ('cos_lr002_wd001',        ['--schedule', 'cosine',   '--lr', '0.002', '--wd', '0.01', '--grad-clip', '0', '--dropout', '0.0', '--label-smooth', '0.0']),
    # 2. Cosine + decoupled weight decay + grad clip
    ('cos_lr003_wd010_clip1',  ['--schedule', 'cosine',   '--lr', '0.003', '--wd', '0.10', '--grad-clip', '1.0', '--dropout', '0.0', '--label-smooth', '0.0']),
    ('cos_lr003_wd030_clip1',  ['--schedule', 'cosine',   '--lr', '0.003', '--wd', '0.30', '--grad-clip', '1.0', '--dropout', '0.0', '--label-smooth', '0.0']),
    ('cos_lr002_wd020_clip1',  ['--schedule', 'cosine',   '--lr', '0.002', '--wd', '0.20', '--grad-clip', '1.0', '--dropout', '0.0', '--label-smooth', '0.0']),
    # 3. Cosine + WD + grad clip + dropout
    ('cos_lr003_wd010_d15',    ['--schedule', 'cosine',   '--lr', '0.003', '--wd', '0.10', '--grad-clip', '1.0', '--dropout', '0.15', '--label-smooth', '0.0']),
    ('cos_lr003_wd020_d20',    ['--schedule', 'cosine',   '--lr', '0.003', '--wd', '0.20', '--grad-clip', '1.0', '--dropout', '0.20', '--label-smooth', '0.0']),
    ('cos_lr004_wd020_d20_ls', ['--schedule', 'cosine',   '--lr', '0.004', '--wd', '0.20', '--grad-clip', '1.0', '--dropout', '0.20', '--label-smooth', '0.05']),
    ('cos_lr003_wd010_d20_ls', ['--schedule', 'cosine',   '--lr', '0.003', '--wd', '0.10', '--grad-clip', '1.0', '--dropout', '0.20', '--label-smooth', '0.05']),
    ('cos_lr002_wd010_d15_ls', ['--schedule', 'cosine',   '--lr', '0.002', '--wd', '0.10', '--grad-clip', '1.0', '--dropout', '0.15', '--label-smooth', '0.05']),
]

def run_one(item):
    tag, extra = item
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    cmd = ['nice', '-n', '10', 'python3', '-u', str(ROOT / 'train_eval.py'),
           '--tag', tag, '--mode', 'rattle_hoisted', '--seed', '9510', '--split', 'dev',
           '--steps', '1024', '--warmup', '64', '--horizon', '1024', '--min-ratio', '0.05'] + extra
    out = subprocess.check_output(cmd, env=env, text=True, timeout=300)
    return json.loads(out.strip().splitlines()[-1])

results = []
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
    for r in ex.map(run_one, CANDIDATES):
        results.append(r)

(ROOT / 'dev_sweep.json').write_text(json.dumps(results, indent=2) + '\n')
print(f"{'TAG':<25} {'384bpb':>8} {'768bpb':>8} {'1024bpb':>8} {'BestDev':>8} {'@step':>6} {'Regress':>8} {'Stop?':>6} {'Sec':>6}")
for r in sorted(results, key=lambda x: x['snapshots']['step_final']['mean_bpb']):
    by_step = {c['steps']: c['mean_bpb'] for c in r['curve']}
    b384 = by_step.get(384, float('nan'))
    b768 = by_step.get(768, float('nan'))
    b1024 = by_step.get(1024, float('nan'))
    best_b = min(by_step.values())
    best_s = min(by_step, key=by_step.get)
    regress = b1024 - best_b
    sec = r['snapshots']['step_final']['train_seconds']
    print(f"{r['tag']:<25} {b384:8.4f} {b768:8.4f} {b1024:8.4f} {best_b:8.4f} {best_s:6d} {regress:+8.4f} {str(r['overfit_stop_triggered']):>6} {sec:6.1f}")
