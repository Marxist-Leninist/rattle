#!/usr/bin/env python3
"""Parity, safety-guard, and CPU speed microbenchmark for Rattle low-memory optimizers."""
import ctypes as C, json, math, pathlib, statistics, time, torch
torch.set_num_threads(1); torch.set_num_interop_threads(1)
ROOT = pathlib.Path(__file__).resolve().parent
lib = C.CDLL(str(ROOT / "librattle_lowmem_opt.so"))

lib.rattle_adamw_fp32_step.argtypes = [C.c_void_p]*4 + [C.c_uint64] + [C.c_float]*7
lib.rattle_adamw_fp32_step.restype = C.c_uint64
lib.rattle_lion_fp32_step.argtypes = [C.c_void_p]*3 + [C.c_uint64] + [C.c_float]*4
lib.rattle_lion_fp32_step.restype = C.c_uint64
lib.rattle_adamw_q8_step.argtypes = [C.c_void_p]*6 + [C.c_uint64] + [C.c_float]*7
lib.rattle_adamw_q8_step.restype = C.c_uint64
lib.rattle_factored_nomom_2d_step.argtypes = [C.c_void_p]*4 + [C.c_uint64]*2 + [C.c_float]*5
lib.rattle_factored_nomom_2d_step.restype = C.c_uint64

torch.manual_seed(20261224)
R, COLS = 256, 256
N = R * COLS
w0 = torch.randn(R, COLS, dtype=torch.float32)
grads = [torch.randn(R, COLS, dtype=torch.float32) * 0.1 for _ in range(25)]

# 1. Lion parity vs independent PyTorch reference
w_r = w0.clone(); m_r = torch.zeros_like(w0)
w_t = w0.clone(); m_t = torch.zeros_like(w0)
for g in grads:
    assert lib.rattle_lion_fp32_step(w_r.data_ptr(), g.data_ptr(), m_r.data_ptr(), N, 3e-4, 0.9, 0.99, 0.1) == N
    u = 0.9 * m_t + 0.1 * g
    w_t = w_t * (1.0 - 3e-4 * 0.1) - 3e-4 * torch.sign(u)
    m_t = 0.99 * m_t + 0.01 * g
lion_max = float((w_r - w_t).abs().max().item())
assert lion_max < 1e-6, f"Lion drift {lion_max}"

# 2. Q8-AdamW parity vs FP32 AdamW (quantization error bounded tightly!)
nb = (N + 255) // 256
w_q = w0.clone(); mq = torch.zeros(N, dtype=torch.int8); vq = torch.zeros(N, dtype=torch.uint8)
sm = torch.zeros(nb, dtype=torch.float32); sv = torch.zeros(nb, dtype=torch.float32)
w_f = w0.clone(); mf = torch.zeros_like(w0); vf = torch.zeros_like(w0)
for t, g in enumerate(grads, 1):
    bc1 = 1.0 / (1.0 - 0.9**t); bc2 = 1.0 / math.sqrt(1.0 - 0.999**t)
    assert lib.rattle_adamw_q8_step(w_q.data_ptr(), g.data_ptr(), mq.data_ptr(), vq.data_ptr(), sm.data_ptr(), sv.data_ptr(), N, 1e-3, 0.9, 0.999, 1e-8, 0.01, bc1, bc2) == N
    assert lib.rattle_adamw_fp32_step(w_f.data_ptr(), g.data_ptr(), mf.data_ptr(), vf.data_ptr(), N, 1e-3, 0.9, 0.999, 1e-8, 0.01, bc1, bc2) == N
q8_rel_l2 = float(torch.linalg.norm(w_q - w_f).item() / torch.linalg.norm(w_f).item())
q8_cos = float(torch.nn.functional.cosine_similarity((w_q - w0).flatten(), (w_f - w0).flatten(), dim=0).item())
assert q8_cos > 0.999, f"Q8 update cosine too low: {q8_cos}"

# 3. 2D Factored-NoMom parity vs exact independent PyTorch Adafactor reference
w_fa = w0.clone(); rv_r = torch.zeros(R, dtype=torch.float32); cv_r = torch.zeros(COLS, dtype=torch.float32)
w_ft = w0.clone(); rv_t = torch.zeros(R, dtype=torch.float32); cv_t = torch.zeros(COLS, dtype=torch.float32)
for t, g in enumerate(grads, 1):
    bc2 = 1.0 / math.sqrt(1.0 - 0.999**t)
    assert lib.rattle_factored_nomom_2d_step(w_fa.data_ptr(), g.data_ptr(), rv_r.data_ptr(), cv_r.data_ptr(), R, COLS, 1e-3, 0.999, 1e-8, 0.01, bc2) == N
    g2 = g * g + 1e-30
    rv_t = 0.999 * rv_t + 0.001 * g2.mean(dim=1)
    cv_t = 0.999 * cv_t + 0.001 * g2.mean(dim=0)
    v_hat = (rv_t / rv_t.mean().clamp(min=1e-30)).unsqueeze(1) * cv_t.unsqueeze(0)
    w_ft = w_ft * (1.0 - 1e-3 * 0.01) - 1e-3 * g / (torch.sqrt(v_hat) * bc2 + 1e-8)
fac_max = float((w_fa - w_ft).abs().max().item())
fac_rel = float(torch.linalg.norm(w_fa - w_ft).item() / torch.linalg.norm(w_ft).item())
assert fac_max < 1e-5, f"Factored drift {fac_max}"

# 4. Negative FFI guards
buf = torch.ones(64, dtype=torch.float32); orig = buf.clone()
guards = {
    "q8_reject_alias": lib.rattle_adamw_q8_step(buf.data_ptr(), buf.data_ptr(), mq.data_ptr(), vq.data_ptr(), sm.data_ptr(), sv.data_ptr(), 64, 1e-3, 0.9, 0.999, 1e-8, 0.01, 10.0, 31.6) == 0,
    "factored_reject_alias": lib.rattle_factored_nomom_2d_step(buf.data_ptr(), buf.data_ptr(), rv_r.data_ptr(), cv_r.data_ptr(), 8, 8, 1e-3, 0.999, 1e-8, 0.01, 31.6) == 0,
    "lion_reject_alias": lib.rattle_lion_fp32_step(buf.data_ptr(), buf.data_ptr(), m_r.data_ptr(), 64, 1e-4, 0.9, 0.99, 0.1) == 0,
    "buf_untouched": bool(torch.equal(buf, orig)),
}
assert all(guards.values()), guards

# 5. Speed microbenchmark at 1024 x 1024 = 1,048,576 params (4 MiB FP32 matrix)
R2, C2 = 1024, 1024
N2 = R2 * C2
nb2 = (N2 + 255) // 256
w2 = torch.randn(R2, C2, dtype=torch.float32); g2 = torch.randn(R2, C2, dtype=torch.float32) * 0.01
m2 = torch.zeros_like(w2); v2 = torch.zeros_like(w2)
mq2 = torch.zeros(N2, dtype=torch.int8); vq2 = torch.zeros(N2, dtype=torch.uint8)
sm2 = torch.zeros(nb2, dtype=torch.float32); sv2 = torch.zeros(nb2, dtype=torch.float32)
rv2 = torch.zeros(R2, dtype=torch.float32); cv2 = torch.zeros(C2, dtype=torch.float32)
pt = torch.nn.Parameter(w2.clone()); pt.grad = g2.clone()
ot = torch.optim.AdamW([pt], lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)

def time_ms(fn, iters=30):
    for _ in range(4): fn()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter(); fn(); ts.append((time.perf_counter() - t0)*1000.0)
    return round(statistics.median(ts), 4)

bc1, bc2 = 1.0 / (1.0 - 0.9**10), 1.0 / math.sqrt(1.0 - 0.999**10)
bench = {
    "n": N2, "shape": [R2, C2],
    "torch_adamw_fp32_ms": time_ms(lambda: ot.step()),
    "rattle_adamw_fp32_ms": time_ms(lambda: lib.rattle_adamw_fp32_step(w2.data_ptr(), g2.data_ptr(), m2.data_ptr(), v2.data_ptr(), N2, 1e-3, 0.9, 0.999, 1e-8, 0.01, bc1, bc2)),
    "rattle_lion_fp32_ms": time_ms(lambda: lib.rattle_lion_fp32_step(w2.data_ptr(), g2.data_ptr(), m2.data_ptr(), N2, 3e-4, 0.9, 0.99, 0.1)),
    "rattle_adamw_q8_ms": time_ms(lambda: lib.rattle_adamw_q8_step(w2.data_ptr(), g2.data_ptr(), mq2.data_ptr(), vq2.data_ptr(), sm2.data_ptr(), sv2.data_ptr(), N2, 1e-3, 0.9, 0.999, 1e-8, 0.01, bc1, bc2)),
    "rattle_factored_nomom_2d_ms": time_ms(lambda: lib.rattle_factored_nomom_2d_step(w2.data_ptr(), g2.data_ptr(), rv2.data_ptr(), cv2.data_ptr(), R2, C2, 1e-3, 0.999, 1e-8, 0.01, bc2)),
}
out = {
    "parity": {
        "lion_max_abs_vs_torch": lion_max,
        "adamw_q8_vs_fp32_rel_l2": q8_rel_l2,
        "adamw_q8_update_cosine_vs_fp32": round(q8_cos, 6),
        "factored_nomom_max_abs_vs_ref": fac_max,
        "factored_nomom_rel_l2_vs_ref": fac_rel,
        "guards": guards,
    },
    "microbench_1024x1024": bench,
}
(ROOT / "LOWMEM-KERNEL-PARITY-AND-BENCH.json").write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=2))
