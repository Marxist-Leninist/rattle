#!/usr/bin/env python3
import concurrent.futures, json, os, subprocess
from pathlib import Path

ROOT = Path('/var/tmp/agy-rattle-adamw-3seed-fix-20261224')
CANDS = [
    ('w2_cos_lr006_wd001_noclip', ['--schedule', 'cosine', '--lr', '0.006', '--wd', '0.01', '--grad-clip', '0',   '--dropout', '0.0']),
    ('w2_cos_lr006_wd001_clip1',  ['--schedule', 'cosine', '--lr', '0.006', '--wd', '0.01', '--grad-clip', '1.0', '--dropout', '0.0']),
    ('w2_cos_lr008_wd002_clip1',  ['--schedule', 'cosine', '--lr', '0.008', '--wd', '0.02', '--grad-clip', '1.0', '--dropout', '0.0']),
    ('w2_cos_lr008_wd005_d05',    ['--schedule', 'cosine', '--lr', '0.008', '--wd', '0.05', '--grad-clip', '1.0', '--dropout', '0.05']),
]

def run_one(item):
    tag, extra = item
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    cmd = ['nice', '-n', '10', 'python3', '-u', str(ROOT / 'train_eval.py'),
           '--tag', tag, '--mode', 'rattle_hoisted', '--seed', '9510', '--split', 'dev',
           '--steps', '1536', '--warmup', '64', '--horizon', '1536', '--min-ratio', '0.05',
           '--eval-steps', '128,256,384,512,768,1024,1280,1536'] + extra
    out = subprocess.check_output(cmd, env=env, text=True, timeout=300)
    return json.loads(out.strip().splitlines()[-1])

results = []
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
    for r in ex.map(run_one, CANDS):
        results.append(r)

(ROOT / 'dev_wave2.json').write_text(json.dumps(results, indent=2) + '\n')
print(f"{'TAG':<26} {'384bpb':>8} {'1024bpb':>8} {'1536bpb':>8} {'BestDev':>8} {'@step':>6} {'Regress':>8} {'Clips':>6} {'Stop?':>6} {'Sec':>6}")
for r in sorted(results, key=lambda x: x['snapshots']['step_final']['mean_bpb']):
    by_step = {c['steps']: c['mean_bpb'] for c in r['curve']}
    best_b = min(by_step.values())
    best_s = min(by_step, key=by_step.get)
    b1536 = by_step[1536]
    print(f"{r['tag']:<26} {by_step[384]:8.4f} {by_step[1024]:8.4f} {b1536:8.4f} {best_b:8.4f} {best_s:6d} {b1536-best_b:+8.4f} {r['clipped_steps']:6d} {str(r['overfit_stop_triggered']):>6} {r['snapshots']['step_final']['train_seconds']:6.1f}")
