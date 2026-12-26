"""Run one matched pairrows training arm using the checked NumPy interface."""
import argparse
import ctypes as ct
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import resource
import time

import numpy as np

from ordered_scatter import F32, load

HERE = Path(__file__).resolve().parent
BASE_SHA = "743184f39e055e570de00657eee060d4f687fc25a3e66d1a952d5f7187d190d6"
FACTOR_SHA = "917999be042799979b08123f19df3bb44a8ae898d9d75c48d24b45d9eb1d1321"


def dependencies():
    if not __debug__:
        raise RuntimeError("the qualified base module requires Python assertions")
    base_path = Path(os.environ.get("PAIRROWS_BASE", HERE.parent /
                                    "factored-pairrows-training-qualified" / "base.py")).resolve()
    factor_path = Path(os.environ["RATTLE_PAIRROWS_DIR"]).resolve() / "librattle_factor.so"
    for path, digest in ((base_path, BASE_SHA), (factor_path, FACTOR_SHA)):
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"version mismatch for {path.name}")
    spec = importlib.util.spec_from_file_location("pairrows_base", base_path)
    b = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(b)
    factor = ct.CDLL(str(factor_path)).factor_update
    factor.argtypes = [F32] * 6 + [ct.c_uint64] * 2 + [ct.c_float] * 7
    factor.restype = ct.c_uint64
    return b, b.lib("rattle"), factor


def flat(x):
    return x.reshape(-1, x.shape[-1])


def forward(b, p, a, add):
    # Same expression order as the qualified model, including before the gather.
    inp, target = a[:, :-1], a[:, 1:]
    x = p["E"][inp]
    q, k, v = x @ p["Q"], x @ p["K"], x @ p["V"]
    z = q @ k.transpose(0, 2, 1) / math.sqrt(b.W)
    z[:, b.MASK] = -1e9
    att = b.softmax(z)
    mix = att @ v
    h = np.tanh(x + mix @ p["O"])
    pred = b.softmax(h @ p["Y"] + p["bias"])
    ii, jj = np.arange(len(a))[:, None], np.arange(b.T)[None, :]
    loss = -np.log(np.maximum(pred[ii, jj, target], 1e-12)).mean()
    d = pred.copy()
    d[ii, jj, target] -= 1
    d /= len(a) * b.T
    gr = {"Y": flat(h).T @ flat(d), "bias": d.sum((0, 1))}
    dh = (d @ p["Y"].T) * (1 - h * h)
    gr["O"] = flat(mix).T @ flat(dh)
    dm = dh @ p["O"].T
    da = dm @ v.transpose(0, 2, 1)
    dv = att.transpose(0, 2, 1) @ dm
    ds = att * (da - (da * att).sum(-1, keepdims=True)) / math.sqrt(b.W)
    dq, dk = ds @ k, ds.transpose(0, 2, 1) @ q
    dx = dh + dq @ p["Q"].T + dk @ p["K"].T + dv @ p["V"].T
    for key, t in [("Q", dq), ("K", dk), ("V", dv)]:
        gr[key] = flat(x).T @ flat(t)
    start = time.perf_counter()
    gr["E"] = np.zeros_like(p["E"])
    add(gr["E"], inp.ravel(), flat(dx))
    return float(loss), gr, time.perf_counter() - start


def ptr(x):
    return x.ctypes.data_as(F32)


def run(arm, seed, steps, directory):
    b, dense, factor = dependencies()
    add = np.add.at if arm == "numpy" else load(directory, arm)
    p = b.init(seed)
    m = {k: np.zeros_like(x) for k, x in p.items()}
    v, scratch = {}, {}
    for k, x in p.items():
        if x.ndim == 2 and sum(x.shape) < x.size:
            v[k + "_row"] = np.zeros(x.shape[0], np.float32)
            v[k + "_col"] = np.zeros(x.shape[1], np.float32)
            scratch[k] = np.zeros(x.shape[1], np.float32)
        else:
            v[k] = np.zeros_like(x)
    rng = np.random.default_rng(seed + 414)
    ev = b.evset("test")
    train = opt = scatter = 0.
    for t in range(1, steps + 1):
        start = time.perf_counter()
        loss, g, elapsed = forward(b, p, b.batch(rng), add)
        scatter += elapsed
        st = time.perf_counter()
        for k, x in p.items():
            gg = np.ascontiguousarray(g[k], dtype=np.float32)
            if not (np.isfinite(gg).all() and np.isfinite(x).all()):
                raise ArithmeticError("non-finite parameter or gradient")
            sc = [float(np.float32(z)) for z in
                  (.003, .01 if k != "bias" else 0, .9, .999, 1 - .9**t, 1 - .999**t, 1e-8)]
            if k in scratch:
                r, c, s = v[k + "_row"], v[k + "_col"], scratch[k]
                if not (all(np.isfinite(z).all() for z in (r, c, m[k]))
                        and (r >= 0).all() and (c >= 0).all()):
                    raise ArithmeticError("invalid factored state")
                count = factor(ptr(x), ptr(gg), ptr(m[k]), ptr(r), ptr(c), ptr(s), *x.shape, *sc)
            else:
                y = v[k]
                if not (np.isfinite(y).all() and (y >= 0).all()):
                    raise ArithmeticError("invalid dense state")
                count = dense(ptr(x), ptr(gg), ptr(m[k]), ptr(y), x.size, *sc)
            if count != x.size:
                raise RuntimeError("native optimizer rejected input")
        end = time.perf_counter()
        train += end - start
        opt += end - st
        if not np.isfinite(loss):
            raise ArithmeticError("non-finite loss")
    state = b"".join(x.tobytes() for arrays in (p, m, v) for x in arrays.values())
    return dict(arm=arm, seed=seed, steps=steps, seconds=train, optimizer_seconds=opt,
                scatter_seconds=scatter, loss=b.score(p, ev), corpus_sha=b.sha(b.manifest_bytes),
                state_sha=hashlib.sha256(state).hexdigest(),
                peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("arm", choices=["numpy", "rattle", "c"])
    cli.add_argument("seed", choices=[15321, 15322, 15323], type=int)
    cli.add_argument("--steps", type=int, default=768)
    cli.add_argument("--directory", type=Path, default=HERE / "build")
    args = cli.parse_args()
    if args.steps < 1:
        cli.error("steps must be positive")
    print(json.dumps(run(args.arm, args.seed, args.steps, args.directory), allow_nan=False))
