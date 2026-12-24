#!/usr/bin/env python3
"""
Full 3-seed held-out TEST qualification (seeds 9511, 9512, 9513) on the exact
393,472-parameter attention model:
- 3 baseline control runs (constant lr=0.012, wd=0.01, no clip, rattle_exact)
- 12 counterbalanced fixed runs (cosine lr=0.006, warmup=64, horizon=1536,
  min_ratio=0.05, wd=0.01, grad_clip=1.0) across modes:
  numpy, rattle_exact, c_exact, rattle_hoisted
Each run executes >=1024 steps AND >=60s equal-time, with finite-diff gradient
check, step-8 exact checkpoint save/reload check, and compiled Rattle policy checks.
"""
import concurrent.futures, ctypes as C, json, os, statistics, subprocess, time
from pathlib import Path

ROOT = Path('/var/tmp/agy-rattle-adamw-3seed-fix-20261224')
SEEDS = [9511, 9512, 9513]
ORDERS = {
    9511: ['numpy', 'rattle_exact', 'c_exact', 'rattle_hoisted'],
    9512: ['rattle_exact', 'c_exact', 'rattle_hoisted', 'numpy'],
    9513: ['c_exact', 'rattle_hoisted', 'numpy', 'rattle_exact'],
}

def run_cmd(tag, mode, seed, fixed):
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    cmd = [
        'nice', '-n', '10', 'python3', '-u', str(ROOT / 'train_eval.py'),
        '--tag', tag, '--mode', mode, '--seed', str(seed), '--split', 'test',
        '--steps', '1024', '--equal-time-sec', '60.0',
        '--eval-steps', '128,256,384,512,768,1024',
        '--dev-monitor-every', '128', '--patience', '4', '--max-regress', '0.10',
        '--grad-check', '--ckpt-check',
    ]
    if fixed:
        cmd += ['--schedule', 'cosine', '--lr', '0.006', '--warmup', '64', '--horizon', '1536',
                '--min-ratio', '0.05', '--wd', '0.01', '--grad-clip', '1.0', '--dropout', '0.0']
    else:
        cmd += ['--schedule', 'constant', '--lr', '0.012', '--warmup', '0', '--horizon', '1536',
                '--min-ratio', '1.0', '--wd', '0.01', '--grad-clip', '0.0', '--dropout', '0.0']
    out = subprocess.check_output(cmd, env=env, text=True, timeout=360)
    rec = json.loads(out.strip().splitlines()[-1])
    with open(ROOT / 'qual_3seed.ndjson', 'a') as f:
        f.write(json.dumps(rec) + '\n')
    print(f"[DONE] {tag} seed={seed} mode={mode} "
          f"384={rec['snapshots']['step_384']['mean_bpb']:.4f} "
          f"1024={rec['snapshots']['step_final']['mean_bpb']:.4f} "
          f"60s={rec['snapshots']['equal_time']['mean_bpb']:.4f}@{rec['snapshots']['equal_time']['steps']} "
          f"opt1024={rec['snapshots']['step_final']['optimizer_seconds']:.3f}s", flush=True)
    return rec

def run_seed_lane(seed):
    lane = []
    # 1. Fixed candidate in counterbalanced order across all 4 modes
    for mode in ORDERS[seed]:
        lane.append(run_cmd('fixed_cos006_clip1', mode, seed, fixed=True))
    # 2. Matched broken baseline control
    lane.append(run_cmd('baseline_const12', 'rattle_exact', seed, fixed=False))
    return lane

t_start = time.time()
(ROOT / 'qual_3seed.ndjson').write_text('')
all_runs = []
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
    for lane in ex.map(run_seed_lane, SEEDS):
        all_runs.extend(lane)

# Organize & verify
by_key = {(r['tag'], r['seed'], r['mode']): r for r in all_runs}

parity_report = {}
seeds_parity_ok = 0
seeds_improved_384 = 0
seeds_improved_1024 = 0
seeds_improved_60s = 0
max_regress_fixed = 0.0
max_regress_base = 0.0
all_ckpt_ok = True

for s in SEEDS:
    r_np = by_key[('fixed_cos006_clip1', s, 'numpy')]
    r_re = by_key[('fixed_cos006_clip1', s, 'rattle_exact')]
    r_ce = by_key[('fixed_cos006_clip1', s, 'c_exact')]
    r_rh = by_key[('fixed_cos006_clip1', s, 'rattle_hoisted')]
    r_bs = by_key[('baseline_const12', s, 'rattle_exact')]

    all_ckpt_ok = all_ckpt_ok and all(x['ckpt_reload_ok'] for x in (r_np, r_re, r_ce, r_rh, r_bs))

    sha384_exact = (
        r_np['snapshots']['step_384']['state_sha']
        == r_re['snapshots']['step_384']['state_sha']
        == r_ce['snapshots']['step_384']['state_sha']
    )
    sha1024_exact = (
        r_np['snapshots']['step_final']['state_sha']
        == r_re['snapshots']['step_final']['state_sha']
        == r_ce['snapshots']['step_final']['state_sha']
    )
    if sha384_exact and sha1024_exact:
        seeds_parity_ok += 1

    b384_fix = r_re['snapshots']['step_384']['mean_bpb']
    b1024_fix = r_re['snapshots']['step_final']['mean_bpb']
    b60s_fix = r_re['snapshots']['equal_time']['mean_bpb']
    b384_bs = r_bs['snapshots']['step_384']['mean_bpb']
    b1024_bs = r_bs['snapshots']['step_final']['mean_bpb']
    b60s_bs = r_bs['snapshots']['equal_time']['mean_bpb']

    if b384_fix < b384_bs: seeds_improved_384 += 1
    if b1024_fix < b1024_bs: seeds_improved_1024 += 1
    if b60s_fix < b60s_bs: seeds_improved_60s += 1

    # Check regression on curve + 60s
    fix_vals = [c['mean_bpb'] for c in r_re['curve']] + [b60s_fix]
    bs_vals = [c['mean_bpb'] for c in r_bs['curve']] + [b60s_bs]
    reg_fix = max(0.0, b60s_fix - min(fix_vals))
    reg_bs = max(0.0, max(b1024_bs, b60s_bs) - min(bs_vals))
    max_regress_fixed = max(max_regress_fixed, reg_fix)
    max_regress_base = max(max_regress_base, reg_bs)

    parity_report[str(s)] = {
        'sha384_numpy_rattle_c_identical': sha384_exact,
        'sha1024_numpy_rattle_c_identical': sha1024_exact,
        'sha384': r_re['snapshots']['step_384']['state_sha'],
        'sha1024': r_re['snapshots']['step_final']['state_sha'],
        'hoisted_vs_exact_bpb_diff_384': abs(r_rh['snapshots']['step_384']['mean_bpb'] - b384_fix),
        'hoisted_vs_exact_bpb_diff_1024': abs(r_rh['snapshots']['step_final']['mean_bpb'] - b1024_fix),
        'baseline_test_bpb': {'step384': b384_bs, 'step1024': b1024_bs, 'eq60s': b60s_bs, 'eq60s_steps': r_bs['snapshots']['equal_time']['steps'], 'overfit_stop_triggered': r_bs['overfit_stop_triggered'], 'overfit_stop_step': r_bs['overfit_stop_step']},
        'fixed_rattle_exact_test_bpb': {'step384': b384_fix, 'step1024': b1024_fix, 'eq60s': b60s_fix, 'eq60s_steps': r_re['snapshots']['equal_time']['steps'], 'overfit_stop_triggered': r_re['overfit_stop_triggered']},
        'fixed_rattle_hoisted_test_bpb': {'step384': r_rh['snapshots']['step_384']['mean_bpb'], 'step1024': r_rh['snapshots']['step_final']['mean_bpb'], 'eq60s': r_rh['snapshots']['equal_time']['mean_bpb'], 'eq60s_steps': r_rh['snapshots']['equal_time']['steps']},
        'opt_sec_1024': {
            'numpy': r_np['snapshots']['step_final']['optimizer_seconds'],
            'rattle_exact': r_re['snapshots']['step_final']['optimizer_seconds'],
            'c_exact': r_ce['snapshots']['step_final']['optimizer_seconds'],
            'rattle_hoisted': r_rh['snapshots']['step_final']['optimizer_seconds'],
        },
        'train_sec_1024': {
            'numpy': r_np['snapshots']['step_final']['train_seconds'],
            'rattle_exact': r_re['snapshots']['step_final']['train_seconds'],
            'c_exact': r_ce['snapshots']['step_final']['train_seconds'],
            'rattle_hoisted': r_rh['snapshots']['step_final']['train_seconds'],
        },
    }

# Call the ACTUAL compiled Rattle C-ABI promote_3seed_gate!
rlib = C.CDLL(str(ROOT / 'librattle_adamw_suite.so'))
rlib.rattle_policy_promote_3seed.argtypes = [C.c_uint64] * 8
rlib.rattle_policy_promote_3seed.restype = C.c_uint64

mean_opt_np_us = int(round(statistics.mean(by_key[('fixed_cos006_clip1', s, 'numpy')]['snapshots']['step_final']['optimizer_seconds'] for s in SEEDS) * 1e6))
mean_opt_re_us = int(round(statistics.mean(by_key[('fixed_cos006_clip1', s, 'rattle_exact')]['snapshots']['step_final']['optimizer_seconds'] for s in SEEDS) * 1e6))
mean_opt_rh_us = int(round(statistics.mean(by_key[('fixed_cos006_clip1', s, 'rattle_hoisted')]['snapshots']['step_final']['optimizer_seconds'] for s in SEEDS) * 1e6))
mean_opt_ce_us = int(round(statistics.mean(by_key[('fixed_cos006_clip1', s, 'c_exact')]['snapshots']['step_final']['optimizer_seconds'] for s in SEEDS) * 1e6))

gate_old_1seed = int(rlib.rattle_policy_promote_3seed(1, 1, 1, int(round(max_regress_base * 1e6)), 50000, mean_opt_re_us, mean_opt_np_us, 1))
gate_baseline_3seed = int(rlib.rattle_policy_promote_3seed(3, 3, 0, int(round(max_regress_base * 1e6)), 50000, mean_opt_re_us, mean_opt_np_us, 1))
gate_fixed_3seed = int(rlib.rattle_policy_promote_3seed(3, seeds_parity_ok, seeds_improved_60s, int(round(max_regress_fixed * 1e6)), 50000, mean_opt_re_us, mean_opt_np_us, int(all_ckpt_ok)))

summary = {
    'elapsed_wall_s': round(time.time() - t_start, 2),
    'corpus_sha': all_runs[0]['corpus_sha'],
    'param_count': all_runs[0]['param_count'],
    'state_bytes': all_runs[0]['state_bytes'],
    'seeds': SEEDS,
    'seeds_parity_ok': seeds_parity_ok,
    'seeds_improved_384': seeds_improved_384,
    'seeds_improved_1024': seeds_improved_1024,
    'seeds_improved_60s': seeds_improved_60s,
    'all_ckpt_reload_ok': all_ckpt_ok,
    'max_regress_fixed_bpb': max_regress_fixed,
    'max_regress_baseline_bpb': max_regress_base,
    'mean_opt_sec_1024': {
        'numpy': round(mean_opt_np_us / 1e6, 4),
        'rattle_exact': round(mean_opt_re_us / 1e6, 4),
        'c_exact': round(mean_opt_ce_us / 1e6, 4),
        'rattle_hoisted': round(mean_opt_rh_us / 1e6, 4),
    },
    'mean_train_sec_1024': {
        m: round(statistics.mean(by_key[('fixed_cos006_clip1', s, m)]['snapshots']['step_final']['train_seconds'] for s in SEEDS), 4)
        for m in ('numpy', 'rattle_exact', 'c_exact', 'rattle_hoisted')
    },
    'mean_test_bpb': {
        'baseline_384': round(statistics.mean(by_key[('baseline_const12', s, 'rattle_exact')]['snapshots']['step_384']['mean_bpb'] for s in SEEDS), 4),
        'baseline_1024': round(statistics.mean(by_key[('baseline_const12', s, 'rattle_exact')]['snapshots']['step_final']['mean_bpb'] for s in SEEDS), 4),
        'baseline_60s': round(statistics.mean(by_key[('baseline_const12', s, 'rattle_exact')]['snapshots']['equal_time']['mean_bpb'] for s in SEEDS), 4),
        'fixed_exact_384': round(statistics.mean(by_key[('fixed_cos006_clip1', s, 'rattle_exact')]['snapshots']['step_384']['mean_bpb'] for s in SEEDS), 4),
        'fixed_exact_1024': round(statistics.mean(by_key[('fixed_cos006_clip1', s, 'rattle_exact')]['snapshots']['step_final']['mean_bpb'] for s in SEEDS), 4),
        'fixed_exact_60s': round(statistics.mean(by_key[('fixed_cos006_clip1', s, 'rattle_exact')]['snapshots']['equal_time']['mean_bpb'] for s in SEEDS), 4),
        'fixed_hoisted_60s': round(statistics.mean(by_key[('fixed_cos006_clip1', s, 'rattle_hoisted')]['snapshots']['equal_time']['mean_bpb'] for s in SEEDS), 4),
    },
    'compiled_rattle_promotion_gate': {
        'old_1seed_rejected': gate_old_1seed == 0,
        'baseline_3seed_rejected': gate_baseline_3seed == 0,
        'fixed_3seed_promoted': gate_fixed_3seed == 1,
    },
    'per_seed': parity_report,
}

(ROOT / 'QUALIFICATION-3SEED-SUMMARY.json').write_text(json.dumps(summary, indent=2) + '\n')
print("=== FINAL 3-SEED QUALIFICATION SUMMARY ===")
print(json.dumps(summary, indent=2))
assert seeds_parity_ok == 3, f"parity failed: {seeds_parity_ok}/3"
assert seeds_improved_1024 == 3 and seeds_improved_60s == 3
assert gate_old_1seed == 0 and gate_baseline_3seed == 0 and gate_fixed_3seed == 1
print("ALL_3_SEEDS_QUALIFIED_AND_PROMOTED")
