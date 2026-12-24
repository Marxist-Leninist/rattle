#!/usr/bin/env python3
"""Parity verification + microbenchmark for compiled Rattle native FP32 optimizers vs C -O3 and PyTorch."""
import ctypes as C
import json
import math
import pathlib
import statistics
import time
import torch

torch.set_num_threads(1)
torch.set_num_interop_threads(1)

ROOT = pathlib.Path(__file__).resolve().parent
rlib = C.CDLL(str(ROOT / "librattle_nn_opt.so"))
clib = C.CDLL(str(ROOT / "libbaseline_c.so"))

rlib.rattle_sgd_step_f32.argtypes = [C.c_void_p, C.c_void_p, C.c_uint64, C.c_float, C.c_float]
rlib.rattle_sgd_step_f32.restype = C.c_uint64
rlib.rattle_momentum_step_f32.argtypes = [C.c_void_p, C.c_void_p, C.c_void_p, C.c_uint64, C.c_float, C.c_float, C.c_float]
rlib.rattle_momentum_step_f32.restype = C.c_uint64
adam_sig = [C.c_void_p]*4 + [C.c_uint64] + [C.c_float]*7
rlib.rattle_adamw_step_f32.argtypes = adam_sig
rlib.rattle_adamw_step_f32.restype = C.c_uint64
rlib.rattle_adamw_fast_step_f32.argtypes = adam_sig
rlib.rattle_adamw_fast_step_f32.restype = C.c_uint64

clib.c_sgd_step_f32.argtypes = rlib.rattle_sgd_step_f32.argtypes
clib.c_sgd_step_f32.restype = C.c_uint64
clib.c_momentum_step_f32.argtypes = rlib.rattle_momentum_step_f32.argtypes
clib.c_momentum_step_f32.restype = C.c_uint64
clib.c_adamw_step_f32.argtypes = adam_sig
clib.c_adamw_step_f32.restype = C.c_uint64

def verify_parity():
    torch.manual_seed(20261224)
    N = 100_000
    steps = 50
    w0 = torch.randn(N, dtype=torch.float32)
    grads = [torch.randn(N, dtype=torch.float32) * 0.1 for _ in range(steps)]
    grads[0][0] = 0.0; grads[0][1] = 1e-20; grads[0][2] = -1e-20; grads[0][3] = 100.0; grads[0][4] = -100.0
    report = {}

    w_r = w0.clone(); w_c = w0.clone(); w_ref = w0.double().clone()
    lr, wd = 0.05, 0.01
    for t in range(steps):
        g = grads[t]
        assert rlib.rattle_sgd_step_f32(w_r.data_ptr(), g.data_ptr(), N, lr, wd) == N
        assert clib.c_sgd_step_f32(w_c.data_ptr(), g.data_ptr(), N, lr, wd) == N
        w_ref = w_ref * (1.0 - lr * wd) - lr * g.double()
    w_r0 = w0.clone(); p_t0 = torch.nn.Parameter(w0.clone())
    opt_t0 = torch.optim.SGD([p_t0], lr=lr, momentum=0.0, weight_decay=0.0)
    for t in range(steps):
        g = grads[t]
        assert rlib.rattle_sgd_step_f32(w_r0.data_ptr(), g.data_ptr(), N, lr, 0.0) == N
        p_t0.grad = g.clone(); opt_t0.step()
    report["sgd"] = {
        "n": N, "steps": steps,
        "max_abs_vs_c_wd": float((w_r - w_c).abs().max().item()),
        "max_abs_vs_fp64_wd": float((w_r.double() - w_ref).abs().max().item()),
        "max_abs_vs_torch_wd0": float((w_r0 - p_t0.detach()).abs().max().item()),
    }

    w_r = w0.clone(); v_r = torch.zeros(N, dtype=torch.float32)
    w_c = w0.clone(); v_c = torch.zeros(N, dtype=torch.float32)
    p_t = torch.nn.Parameter(w0.clone())
    opt_t = torch.optim.SGD([p_t], lr=0.02, momentum=0.9, weight_decay=0.0)
    for t in range(steps):
        g = grads[t]
        assert rlib.rattle_momentum_step_f32(w_r.data_ptr(), g.data_ptr(), v_r.data_ptr(), N, 0.02, 0.9, 0.0) == N
        assert clib.c_momentum_step_f32(w_c.data_ptr(), g.data_ptr(), v_c.data_ptr(), N, 0.02, 0.9, 0.0) == N
        p_t.grad = g.clone(); opt_t.step()
    report["momentum"] = {
        "n": N, "steps": steps,
        "max_abs_vs_c": float((w_r - w_c).abs().max().item()),
        "max_abs_vs_torch": float((w_r - p_t.detach()).abs().max().item()),
        "rel_l2_vs_torch": float(torch.linalg.norm(w_r - p_t.detach()).item() / torch.linalg.norm(p_t.detach()).item()),
    }

    w_r = w0.clone(); m_r = torch.zeros(N, dtype=torch.float32); v_r = torch.zeros(N, dtype=torch.float32)
    w_f = w0.clone(); m_f = torch.zeros(N, dtype=torch.float32); v_f = torch.zeros(N, dtype=torch.float32)
    w_c = w0.clone(); m_c = torch.zeros(N, dtype=torch.float32); v_c = torch.zeros(N, dtype=torch.float32)
    p_t = torch.nn.Parameter(w0.clone())
    opt_t = torch.optim.AdamW([p_t], lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
    lr, b1, b2, eps, wd = 1e-3, 0.9, 0.999, 1e-8, 0.01
    for t in range(1, steps + 1):
        g = grads[t - 1]
        bc1_inv = 1.0 / (1.0 - b1 ** t); bc2_sqrt_inv = 1.0 / math.sqrt(1.0 - b2 ** t)
        assert rlib.rattle_adamw_step_f32(w_r.data_ptr(), g.data_ptr(), m_r.data_ptr(), v_r.data_ptr(), N, lr, b1, b2, eps, wd, bc1_inv, bc2_sqrt_inv) == N
        assert rlib.rattle_adamw_fast_step_f32(w_f.data_ptr(), g.data_ptr(), m_f.data_ptr(), v_f.data_ptr(), N, lr, b1, b2, eps, wd, bc1_inv, bc2_sqrt_inv) == N
        assert clib.c_adamw_step_f32(w_c.data_ptr(), g.data_ptr(), m_c.data_ptr(), v_c.data_ptr(), N, lr, b1, b2, eps, wd, bc1_inv, bc2_sqrt_inv) == N
        p_t.grad = g.clone(); opt_t.step()
    report["adamw_exact_2nr"] = {
        "n": N, "steps": steps,
        "max_abs_vs_c": float((w_r - w_c).abs().max().item()),
        "max_abs_vs_torch": float((w_r - p_t.detach()).abs().max().item()),
        "rel_l2_vs_torch": float(torch.linalg.norm(w_r - p_t.detach()).item() / torch.linalg.norm(p_t.detach()).item()),
    }
    report["adamw_fast_1nr"] = {
        "n": N, "steps": steps,
        "max_abs_vs_c": float((w_f - w_c).abs().max().item()),
        "max_abs_vs_torch": float((w_f - p_t.detach()).abs().max().item()),
        "rel_l2_vs_torch": float(torch.linalg.norm(w_f - p_t.detach()).item() / torch.linalg.norm(p_t.detach()).item()),
    }

    buf = torch.ones(16, dtype=torch.float32); orig = buf.clone()
    gbuf = torch.ones(16, dtype=torch.float32); mbuf = torch.zeros(16, dtype=torch.float32); vbuf = torch.zeros(16, dtype=torch.float32)
    guards = {
        "sgd_reject_alias": rlib.rattle_sgd_step_f32(buf.data_ptr(), buf.data_ptr(), 16, 0.1, 0.0) == 0,
        "sgd_reject_null": rlib.rattle_sgd_step_f32(0, gbuf.data_ptr(), 16, 0.1, 0.0) == 0,
        "sgd_reject_unaligned": rlib.rattle_sgd_step_f32(buf.data_ptr() + 2, gbuf.data_ptr(), 8, 0.1, 0.0) == 0,
        "sgd_reject_nan_lr": rlib.rattle_sgd_step_f32(buf.data_ptr(), gbuf.data_ptr(), 16, float("nan"), 0.0) == 0,
        "mom_reject_alias": rlib.rattle_momentum_step_f32(buf.data_ptr(), gbuf.data_ptr(), buf.data_ptr(), 16, 0.1, 0.9, 0.0) == 0,
        "adamw_reject_alias": rlib.rattle_adamw_step_f32(buf.data_ptr(), gbuf.data_ptr(), mbuf.data_ptr(), mbuf.data_ptr(), 16, 1e-3, 0.9, 0.999, 1e-8, 0.01, 10.0, 31.6) == 0,
        "adamw_reject_zero_eps": rlib.rattle_adamw_step_f32(buf.data_ptr(), gbuf.data_ptr(), mbuf.data_ptr(), vbuf.data_ptr(), 16, 1e-3, 0.9, 0.999, 0.0, 0.01, 10.0, 31.6) == 0,
        "buffer_untouched_after_rejects": bool(torch.equal(buf, orig)),
    }
    assert all(guards.values()), f"Guard failure: {guards}"
    assert report["sgd"]["max_abs_vs_torch_wd0"] < 1e-6
    assert report["momentum"]["max_abs_vs_torch"] < 1e-5
    assert report["adamw_exact_2nr"]["max_abs_vs_torch"] < 1e-5
    assert report["adamw_fast_1nr"]["max_abs_vs_torch"] < 1e-4
    report["guards"] = guards
    return report

def bench_kernels():
    sizes = [16_800, 262_144, 1_048_576, 4_194_304]
    results = {}
    for N in sizes:
        iters = 300 if N <= 262_144 else (60 if N == 1_048_576 else 20)
        warmup = 5
        w0 = torch.randn(N, dtype=torch.float32)
        g = torch.randn(N, dtype=torch.float32) * 0.01

        def time_fn(fn):
            for _ in range(warmup): fn()
            times = []
            for _ in range(iters):
                t0 = time.perf_counter(); fn(); times.append((time.perf_counter() - t0) * 1000.0)
            return statistics.median(times)

        wr = w0.clone(); wc = w0.clone()
        pt = torch.nn.Parameter(w0.clone()); pt.grad = g.clone(); ot = torch.optim.SGD([pt], lr=1e-3)
        sgd_r = time_fn(lambda: rlib.rattle_sgd_step_f32(wr.data_ptr(), g.data_ptr(), N, 1e-3, 0.0))
        sgd_c = time_fn(lambda: clib.c_sgd_step_f32(wc.data_ptr(), g.data_ptr(), N, 1e-3, 0.0))
        sgd_t = time_fn(lambda: ot.step())

        wr = w0.clone(); vr = torch.zeros(N, dtype=torch.float32)
        wc = w0.clone(); vc = torch.zeros(N, dtype=torch.float32)
        pt = torch.nn.Parameter(w0.clone()); pt.grad = g.clone(); ot = torch.optim.SGD([pt], lr=1e-3, momentum=0.9)
        mom_r = time_fn(lambda: rlib.rattle_momentum_step_f32(wr.data_ptr(), g.data_ptr(), vr.data_ptr(), N, 1e-3, 0.9, 0.0))
        mom_c = time_fn(lambda: clib.c_momentum_step_f32(wc.data_ptr(), g.data_ptr(), vc.data_ptr(), N, 1e-3, 0.9, 0.0))
        mom_t = time_fn(lambda: ot.step())

        wr = w0.clone(); mr = torch.zeros(N, dtype=torch.float32); vr = torch.zeros(N, dtype=torch.float32)
        wrf = w0.clone(); mrf = torch.zeros(N, dtype=torch.float32); vrf = torch.zeros(N, dtype=torch.float32)
        wc = w0.clone(); mc = torch.zeros(N, dtype=torch.float32); vc = torch.zeros(N, dtype=torch.float32)
        pt = torch.nn.Parameter(w0.clone()); pt.grad = g.clone()
        ot = torch.optim.AdamW([pt], lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
        bc1_inv = 1.0 / (1.0 - 0.9**10); bc2_inv = 1.0 / math.sqrt(1.0 - 0.999**10)
        ad_r = time_fn(lambda: rlib.rattle_adamw_step_f32(wr.data_ptr(), g.data_ptr(), mr.data_ptr(), vr.data_ptr(), N, 1e-3, 0.9, 0.999, 1e-8, 0.01, bc1_inv, bc2_inv))
        ad_rf = time_fn(lambda: rlib.rattle_adamw_fast_step_f32(wrf.data_ptr(), g.data_ptr(), mrf.data_ptr(), vrf.data_ptr(), N, 1e-3, 0.9, 0.999, 1e-8, 0.01, bc1_inv, bc2_inv))
        ad_c = time_fn(lambda: clib.c_adamw_step_f32(wc.data_ptr(), g.data_ptr(), mc.data_ptr(), vc.data_ptr(), N, 1e-3, 0.9, 0.999, 1e-8, 0.01, bc1_inv, bc2_inv))
        ad_t = time_fn(lambda: ot.step())

        results[str(N)] = {
            "sgd_ms": {"rattle": round(sgd_r, 4), "c_o3": round(sgd_c, 4), "torch_cpu": round(sgd_t, 4), "rattle_vs_torch_x": round(sgd_t / sgd_r, 2), "rattle_vs_c_x": round(sgd_c / sgd_r, 2), "rattle_gbps": round((12*N)/(sgd_r*1e6), 2)},
            "momentum_ms": {"rattle": round(mom_r, 4), "c_o3": round(mom_c, 4), "torch_cpu": round(mom_t, 4), "rattle_vs_torch_x": round(mom_t / mom_r, 2), "rattle_vs_c_x": round(mom_c / mom_r, 2), "rattle_gbps": round((20*N)/(mom_r*1e6), 2)},
            "adamw_ms": {"rattle_exact_2nr": round(ad_r, 4), "rattle_fast_1nr": round(ad_rf, 4), "c_o3": round(ad_c, 4), "torch_cpu": round(ad_t, 4), "rattle_exact_vs_torch_x": round(ad_t / ad_r, 2), "rattle_fast_vs_torch_x": round(ad_t / ad_rf, 2), "rattle_fast_vs_c_x": round(ad_c / ad_rf, 2), "rattle_exact_gbps": round((28*N)/(ad_r*1e6), 2)},
        }
    return results

out = {"parity": verify_parity(), "microbenchmark": bench_kernels()}
(ROOT / "KERNEL-PARITY-AND-BENCH.json").write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=2))
