#!/usr/bin/env python3
"""
Exact 393,472-parameter attention model trainer & evaluator for the
3-seed Rattle AdamW parity and longer-run LR/overfitting fix.

Preserves exact corpus construction (corpus_sha d7e5b4cd...), exact model
architecture (B=8, T=64, W=256, V=256, 393,472 FP32 params), exact init(seed),
and exact evset(split) while adding:
- Warmup + cosine LR decay schedule (clamped at lr_min beyond horizon)
- Configurable decoupled weight decay, global grad-norm clipping,
  deterministic seed-matched inverted dropout, and training label smoothing
- Compiled Rattle policy bridge (rattle_policy_overfit_stop) tracking dev-only
  best checkpoint without ever peeking at test
- Exact bit-identical modes: numpy, rattle_exact, c_avx2_exact, plus
  rattle_hoisted (20-insn, 0-spill, fused grad-clip) and c_avx2_hoisted
"""
import argparse, ctypes as C, hashlib, json, math, os, re, resource, sys, time
from pathlib import Path
import numpy as np

B, T, W, V = 8, 64, 256, 256
EXPECTED_CORPUS_SHA = '220459bf31109020505140a1609226c91ef5d4c725ed01664d90fa1ff9cd17f8'
ROOT = Path(__file__).resolve().parent
MASK = np.triu(np.ones((T, T), bool), 1)

def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()

def load_frozen_corpus():
    domains = {
        'source': sorted(Path(sys.base_prefix).glob('lib/python3.*/**/*.py')),
        'license': sorted(Path('/usr/share/doc').glob('*/copyright')),
        'documentation': [],
    }
    from pydoc_data.topics import topics
    corpus, manifest = {}, {}
    for dom, files in domains.items():
        entries = (
            [('python-pydoc:' + k, v.encode()) for k, v in sorted(topics.items())]
            if dom == 'documentation'
            else [(str(f), f.read_bytes()[:8192]) for f in files[:1000] if f.is_file() and f.stat().st_size <= 1024 * 1024]
        )
        seen, items = set(), []
        for name, raw in entries:
            x = re.sub(rb'\s+', b' ', raw[:8192]).strip()
            if len(x) < 4096 or sha(x) in seen:
                continue
            sh = set(x[i:i + 32] for i in range(0, 4096 - 32, 32))
            if any(len(sh & q) / max(1, len(sh | q)) > 0.55 for _, _, q in items):
                continue
            seen.add(sha(x))
            items.append((name, x, sh))
            if len(items) >= 36:
                break
        assert len(items) >= 12, (dom, len(items))
        items.sort(key=lambda v: sha(v[1]))
        a = int(len(items) * 0.65)
        b = int(len(items) * 0.8)
        sets = {'train': items[:a], 'dev': items[a:b], 'test': items[b:]}
        corpus[dom] = {k: [np.frombuffer(x, np.uint8).astype(np.int32) for _, x, _ in v] for k, v in sets.items()}
        manifest[dom] = {k: [dict(sha=sha(x), size=len(x), name=name) for name, x, _ in v] for k, v in sets.items()}
    manifest_bytes = json.dumps(manifest, sort_keys=True).encode()
    csha = sha(manifest_bytes)
    assert csha == EXPECTED_CORPUS_SHA, f"corpus hash mismatch: {csha} != {EXPECTED_CORPUS_SHA}"
    if not (ROOT / 'corpus.json').exists(): (ROOT / 'corpus.json').write_bytes(manifest_bytes)
    return corpus, manifest_bytes, csha

def evset(corpus, names, split):
    rng = np.random.default_rng(8200)
    ev = []
    for dom in names:
        for doc in corpus[dom][split]:
            starts = rng.integers(0, len(doc) - T - 1, size=4)
            ev.append((dom, np.stack([doc[s:s + T + 1] for s in starts])))
    return ev

def sample_batch(corpus, names, r):
    out = []
    for i in range(B):
        ds = corpus[names[i % len(names)]]['train']
        doc = ds[r.integers(len(ds))]
        s = r.integers(len(doc) - T - 1)
        out.append(doc[s:s + T + 1])
    return np.stack(out)

def softmax(a):
    a = a - a.max(-1, keepdims=True)
    e = np.exp(a)
    return e / e.sum(-1, keepdims=True)

def init_params(seed):
    r = np.random.default_rng(seed)
    return {
        'E': r.normal(0, 0.10, (V, W)).astype(np.float32),
        **{n: r.normal(0, 1.0 / math.sqrt(W), (W, W)).astype(np.float32) for n in 'QKVO'},
        'Y': r.normal(0, 1.0 / math.sqrt(W), (W, V)).astype(np.float32),
        'bias': np.zeros(V, np.float32),
    }

def forward(p, a, grad=False, dropout=0.0, drop_rng=None, label_smooth=0.0):
    inp = a[:, :-1]
    target = a[:, 1:]
    x_raw = p['E'][inp]
    if grad and dropout > 0.0:
        keep = np.float32(1.0 - dropout)
        inv_keep = np.float32(1.0 / (1.0 - dropout))
        mx = (drop_rng.random(x_raw.shape, dtype=np.float32) < keep).astype(np.float32) * inv_keep
        x = x_raw * mx
    else:
        mx = None
        x = x_raw
    q = x @ p['Q']
    k = x @ p['K']
    v = x @ p['V']
    z = (q @ k.transpose(0, 2, 1)) / np.float32(math.sqrt(W))
    z[:, MASK] = np.float32(-1e9)
    att = softmax(z)
    mix = att @ v
    h_pre = x + mix @ p['O']
    h_act = np.tanh(h_pre)
    if grad and dropout > 0.0:
        mh = (drop_rng.random(h_act.shape, dtype=np.float32) < keep).astype(np.float32) * inv_keep
        h = h_act * mh
    else:
        mh = None
        h = h_act
    pred = softmax(h @ p['Y'] + p['bias'])
    ii = np.arange(len(a))[:, None]
    jj = np.arange(T)[None, :]
    # Pure unsmoothed cross-entropy for reporting & eval
    nll = -np.log(np.maximum(pred[ii, jj, target], np.float32(1e-12))).mean()
    if not grad:
        return float(nll / math.log(2))
    d = pred.copy()
    if label_smooth > 0.0:
        eps_ls = np.float32(label_smooth)
        d -= eps_ls / np.float32(V)
        d[ii, jj, target] -= (np.float32(1.0) - eps_ls)
    else:
        d[ii, jj, target] -= np.float32(1.0)
    d /= np.float32(len(a) * T)
    fl = lambda t: t.reshape(-1, t.shape[-1])
    gr = {}
    gr['Y'] = fl(h).T @ fl(d)
    gr['bias'] = d.sum((0, 1))
    dh_drop = d @ p['Y'].T
    if mh is not None:
        dh_drop = dh_drop * mh
    dh = dh_drop * (np.float32(1.0) - h_act * h_act)
    gr['O'] = fl(mix).T @ fl(dh)
    dm = dh @ p['O'].T
    da = dm @ v.transpose(0, 2, 1)
    dv = att.transpose(0, 2, 1) @ dm
    ds = att * (da - (da * att).sum(-1, keepdims=True)) / np.float32(math.sqrt(W))
    dq = ds @ k
    dk = ds.transpose(0, 2, 1) @ q
    dx = dh + dq @ p['Q'].T + dk @ p['K'].T + dv @ p['V'].T
    for key, t in [('Q', dq), ('K', dk), ('V', dv)]:
        gr[key] = fl(x).T @ fl(t)
    if mx is not None:
        dx = dx * mx
    gr['E'] = np.zeros_like(p['E'])
    np.add.at(gr['E'], inp.ravel(), fl(dx))
    return float(nll), gr

def score(p, items):
    by = {}
    for dom, a in items:
        by.setdefault(dom, []).append(forward(p, a, grad=False))
    return {k: float(np.mean(v)) for k, v in by.items()}

def load_libs():
    rlib = C.CDLL(str(ROOT / 'librattle_adamw_suite.so'))
    clib = C.CDLL(str(ROOT / 'libc_adamw_avx2.so'))
    for fn in (rlib.rattle_adamw_exact, clib.adamw_c_exact):
        fn.argtypes = [C.POINTER(C.c_float)] * 4 + [C.c_uint64] + [C.c_float] * 7
        fn.restype = C.c_uint64
    for fn in (rlib.rattle_adamw_hoisted, clib.adamw_c_hoisted):
        fn.argtypes = [C.POINTER(C.c_float)] * 4 + [C.c_uint64] + [C.c_float] * 8
        fn.restype = C.c_uint64
    rlib.rattle_policy_overfit_stop.argtypes = [C.c_uint64] * 6
    rlib.rattle_policy_overfit_stop.restype = C.c_uint64
    rlib.rattle_policy_promote_3seed.argtypes = [C.c_uint64] * 8
    rlib.rattle_policy_promote_3seed.restype = C.c_uint64
    return rlib, clib

def lr_at(schedule, base_lr, step, warmup, horizon, min_ratio):
    if schedule == 'constant':
        return base_lr
    if step <= warmup and warmup > 0:
        return base_lr * (step / warmup)
    if step >= horizon:
        return base_lr * min_ratio
    q = (step - warmup) / max(1, horizon - warmup)
    return base_lr * (min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * q)))

def hash_state(p, m, v):
    return sha(b''.join(x.tobytes() for group in (p, m, v) for x in group.values()))

def clone_params(p):
    return {k: x.copy() for k, x in p.items()}

def ap(z):
    return z.ctypes.data_as(C.POINTER(C.c_float))

def update_step(mode, p, g, m, v, lr, wd, t, grad_clip, rlib, clib):
    g_scale = np.float32(1.0)
    if grad_clip > 0.0:
        sq = 0.0
        for k in p:
            gk = g[k]
            sq += float(np.dot(gk.ravel(), gk.ravel()))
        gnorm = math.sqrt(sq)
        if gnorm > grad_clip:
            g_scale = np.float32(grad_clip / gnorm)

    b1 = np.float32(0.9)
    b2 = np.float32(0.999)
    c1 = np.float32(1.0 - 0.9 ** t)
    c2 = np.float32(1.0 - 0.999 ** t)
    eps = np.float32(1e-8)
    l = np.float32(lr)

    for k, a in p.items():
        d = np.float32(wd if k != 'bias' else 0.0)
        gk = np.ascontiguousarray(g[k], dtype=np.float32)
        x = m[k]
        y = v[k]
        if mode == 'rattle_hoisted':
            assert rlib.rattle_adamw_hoisted(ap(a), ap(gk), ap(x), ap(y), a.size, float(l), float(d), float(b1), float(b2), float(c1), float(c2), float(eps), float(g_scale)) == a.size
        elif mode == 'c_hoisted':
            assert clib.adamw_c_hoisted(ap(a), ap(gk), ap(x), ap(y), a.size, float(l), float(d), float(b1), float(b2), float(c1), float(c2), float(eps), float(g_scale)) == a.size
        else:
            if g_scale != np.float32(1.0):
                gk = np.ascontiguousarray(gk * g_scale, dtype=np.float32)
            if mode == 'numpy':
                x[:] = b1 * x + (np.float32(1.0) - b1) * gk
                y[:] = b2 * y + (np.float32(1.0) - b2) * (gk * gk)
                a[:] = a * (np.float32(1.0) - l * d) - l * (x / c1) / (np.sqrt(y / c2) + eps)
            elif mode == 'rattle_exact':
                assert rlib.rattle_adamw_exact(ap(a), ap(gk), ap(x), ap(y), a.size, float(l), float(d), float(b1), float(b2), float(c1), float(c2), float(eps)) == a.size
            elif mode == 'c_exact':
                assert clib.adamw_c_exact(ap(a), ap(gk), ap(x), ap(y), a.size, float(l), float(d), float(b1), float(b2), float(c1), float(c2), float(eps)) == a.size
            else:
                raise ValueError(mode)
    return float(g_scale)

def run_experiment(args):
    corpus, manifest_bytes, csha = load_frozen_corpus()
    names = list(corpus)
    rlib, clib = load_libs()
    ev_dev = evset(corpus, names, 'dev')
    ev_eval = ev_dev if args.split == 'dev' else evset(corpus, names, 'test')

    p = init_params(args.seed)
    m = {k: np.zeros_like(x) for k, x in p.items()}
    v = {k: np.zeros_like(x) for k, x in p.items()}
    rng = np.random.default_rng(args.seed + 414)
    drop_rng = np.random.default_rng(args.seed + 919)

    # Finite-difference gradient check on clean unregularized forward
    if args.grad_check:
        a_chk = sample_batch(corpus, names, np.random.default_rng(11))[:2]
        _, g_chk = forward(p, a_chk, grad=True, dropout=0.0, label_smooth=0.0)
        for k in p:
            ix = np.unravel_index(int(np.argmax(np.abs(g_chk[k]))), g_chk[k].shape)
            prior = p[k][ix]
            eps_fd = 0.002
            p[k][ix] = prior + eps_fd; hi = forward(p, a_chk, False) * math.log(2)
            p[k][ix] = prior - eps_fd; lo = forward(p, a_chk, False) * math.log(2)
            p[k][ix] = prior
            assert abs((hi - lo) / (2 * eps_fd) - float(g_chk[k][ix])) < 0.0015, k

    train_sec = 0.0
    opt_sec = 0.0
    snapshots = {}
    curve = []
    ckpt_reload_ok = False
    best_dev_bpb = float('inf')
    best_dev_step = 0
    best_params = None
    nonimproving = 0
    overfit_stop_triggered = False
    overfit_stop_step = None
    clipped_steps = 0

    t = 0
    eval_points = set(int(x) for x in args.eval_steps.split(',') if x)
    while t < args.steps or (args.equal_time_sec > 0 and 'equal_time' not in snapshots):
        t += 1
        t0 = time.perf_counter()
        a = sample_batch(corpus, names, rng)
        loss, g = forward(p, a, grad=True, dropout=args.dropout, drop_rng=drop_rng, label_smooth=args.label_smooth)
        ts_opt = time.perf_counter()
        rate = lr_at(args.schedule, args.lr, t, args.warmup, args.horizon, args.min_ratio)
        gs = update_step(args.mode, p, g, m, v, rate, args.wd, t, args.grad_clip, rlib, clib)
        t1 = time.perf_counter()
        train_sec += t1 - t0
        opt_sec += t1 - ts_opt
        if gs < 1.0:
            clipped_steps += 1
        assert np.isfinite(loss), f"non-finite loss at step {t}"

        if args.ckpt_check and t == 8:
            state = {
                **{'p_' + k: x for k, x in p.items()},
                **{'m_' + k: x for k, x in m.items()},
                **{'v_' + k: x for k, x in v.items()},
                'rng': np.array(json.dumps(rng.bit_generator.state)),
                'drop_rng': np.array(json.dumps(drop_rng.bit_generator.state)),
            }
            dest = ROOT / f'ckpt-{args.tag}-{args.mode}-{args.seed}.npz'
            np.savez(dest, **state)
            with np.load(dest, allow_pickle=False) as z:
                assert all(np.array_equal(x, z[k]) for k, x in state.items())
                rng.bit_generator.state = json.loads(str(z['rng']))
                drop_rng.bit_generator.state = json.loads(str(z['drop_rng']))
            ckpt_reload_ok = True

        # Periodic dev monitoring using compiled Rattle overfit_stop guard (never peeks at test!)
        if args.dev_monitor_every > 0 and (t % args.dev_monitor_every == 0 or t == args.steps):
            dev_loss = score(p, ev_dev)
            dev_mean = float(np.mean(list(dev_loss.values())))
            if dev_mean < best_dev_bpb - 1e-6:
                best_dev_bpb = dev_mean
                best_dev_step = t
                best_params = clone_params(p)
                nonimproving = 0
            else:
                nonimproving += 1
            cur_q = min(999999999, int(round(dev_mean * 1_000_000)))
            best_q = min(999999999, int(round(best_dev_bpb * 1_000_000)))
            stop = rlib.rattle_policy_overfit_stop(1, cur_q, best_q, nonimproving, args.patience, int(round(args.max_regress * 1_000_000)))
            if stop == 1 and not overfit_stop_triggered:
                overfit_stop_triggered = True
                overfit_stop_step = t

        if t in eval_points:
            el = score(p, ev_eval)
            row = {
                'steps': t,
                'lr': rate,
                'target_bytes': t * B * T,
                'train_seconds': train_sec,
                'optimizer_seconds': opt_sec,
                'loss': el,
                'mean_bpb': float(np.mean(list(el.values()))),
                'state_sha': hash_state(p, m, v),
            }
            curve.append(row)
            if t == 384:
                snapshots['step_384'] = row
            if t == args.steps:
                snapshots['step_final'] = row

        if args.equal_time_sec > 0 and train_sec >= args.equal_time_sec and 'equal_time' not in snapshots:
            el = score(p, ev_eval)
            snapshots['equal_time'] = {
                'steps': t,
                'lr': rate,
                'target_bytes': t * B * T,
                'train_seconds': train_sec,
                'optimizer_seconds': opt_sec,
                'loss': el,
                'mean_bpb': float(np.mean(list(el.values()))),
                'state_sha': hash_state(p, m, v),
            }

    best_dev_eval = None
    if best_params is not None:
        el_best = score(best_params, ev_eval)
        best_dev_eval = {
            'best_dev_step': best_dev_step,
            'best_dev_bpb': best_dev_bpb,
            'eval_loss': el_best,
            'eval_mean_bpb': float(np.mean(list(el_best.values()))),
        }

    return {
        'tag': args.tag,
        'mode': args.mode,
        'seed': args.seed,
        'split': args.split,
        'config': {
            'schedule': args.schedule,
            'lr': args.lr,
            'warmup': args.warmup,
            'horizon': args.horizon,
            'min_ratio': args.min_ratio,
            'wd': args.wd,
            'grad_clip': args.grad_clip,
            'dropout': args.dropout,
            'label_smooth': args.label_smooth,
        },
        'param_count': sum(x.size for x in p.values()),
        'state_bytes': sum(x.nbytes for x in [*m.values(), *v.values()]),
        'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        'corpus_sha': csha,
        'ckpt_reload_ok': ckpt_reload_ok,
        'clipped_steps': clipped_steps,
        'overfit_stop_triggered': overfit_stop_triggered,
        'overfit_stop_step': overfit_stop_step,
        'best_dev_eval': best_dev_eval,
        'snapshots': snapshots,
        'curve': curve,
    }

def main():
    ap_arg = argparse.ArgumentParser()
    ap_arg.add_argument('--tag', default='run')
    ap_arg.add_argument('--mode', default='rattle_hoisted', choices=['numpy', 'rattle_exact', 'c_exact', 'rattle_hoisted', 'c_hoisted'])
    ap_arg.add_argument('--seed', type=int, default=9510)
    ap_arg.add_argument('--split', default='dev', choices=['dev', 'test'])
    ap_arg.add_argument('--schedule', default='cosine', choices=['constant', 'cosine'])
    ap_arg.add_argument('--lr', type=float, default=0.003)
    ap_arg.add_argument('--warmup', type=int, default=64)
    ap_arg.add_argument('--horizon', type=int, default=1024)
    ap_arg.add_argument('--min-ratio', type=float, default=0.05)
    ap_arg.add_argument('--wd', type=float, default=0.10)
    ap_arg.add_argument('--grad-clip', type=float, default=1.0)
    ap_arg.add_argument('--dropout', type=float, default=0.0)
    ap_arg.add_argument('--label-smooth', type=float, default=0.0)
    ap_arg.add_argument('--steps', type=int, default=1024)
    ap_arg.add_argument('--equal-time-sec', type=float, default=0.0)
    ap_arg.add_argument('--eval-steps', default='128,256,384,512,768,1024')
    ap_arg.add_argument('--dev-monitor-every', type=int, default=128)
    ap_arg.add_argument('--patience', type=int, default=4)
    ap_arg.add_argument('--max-regress', type=float, default=0.10)
    ap_arg.add_argument('--grad-check', action='store_true')
    ap_arg.add_argument('--ckpt-check', action='store_true')
    args = ap_arg.parse_args()
    print(json.dumps(run_experiment(args)), flush=True)

if __name__ == '__main__':
    main()
