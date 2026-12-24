#!/usr/bin/env python3
"""Part A (Exact Parity + 1M-Param Fused-Clip Speedup) & Part B (256-Step 3-Seed Locked-Test Overfitting Audit)."""
import ctypes as C
import hashlib
import json
import math
import pathlib
import struct
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(4)
torch.set_num_interop_threads(1)

WORK = pathlib.Path("/mnt/geth-vol1/agy-rattle-1p4m-overfit-promotion-20261224")
DATA_DIR = pathlib.Path("/var/tmp/dyadic-source-repro.AtVAkn")
DSO_PATH = WORK / "librattle_stable_opt.so"

# Freeze disjoint dev (first half, already used ONLY on dev seed 9510) vs locked test (second half, NEVER touched during tuning)
raw_ho = (DATA_DIR / "heldout.u8").read_bytes()
SEQ_LEN = 64
BATCH_SIZE = 8
n_ho_all = (len(raw_ho) - 1) // SEQ_LEN  # 107
dev_seqs = n_ho_all // 2  # 53
locked_test_bytes = raw_ho[dev_seqs * SEQ_LEN:]  # 54 sequences (3520 bytes)
LOCKED_TEST_FILE = WORK / "locked_test.u8"
LOCKED_TEST_FILE.write_bytes(locked_test_bytes)

raw_tr = (DATA_DIR / "train-6201.u8").read_bytes()
tr_t = torch.tensor(list(raw_tr), dtype=torch.long)
te_t = torch.tensor(list(locked_test_bytes), dtype=torch.long)
n_tr = (len(tr_t) - 1) // SEQ_LEN
tr_x = torch.stack([tr_t[i * SEQ_LEN : i * SEQ_LEN + SEQ_LEN] for i in range(n_tr)])
tr_y = torch.stack([tr_t[i * SEQ_LEN + 1 : i * SEQ_LEN + SEQ_LEN + 1] for i in range(n_tr)])
n_te = (len(te_t) - 1) // SEQ_LEN
te_x = torch.stack([te_t[i * SEQ_LEN : i * SEQ_LEN + SEQ_LEN] for i in range(n_te)])
te_y = torch.stack([te_t[i * SEQ_LEN + 1 : i * SEQ_LEN + SEQ_LEN + 1] for i in range(n_te)])

lib = C.CDLL(str(DSO_PATH))
lib.rattle_adamw_hoisted_clip_step.argtypes = [C.c_void_p]*4 + [C.c_uint64] + [C.c_float]*8
lib.rattle_adamw_hoisted_clip_step.restype = C.c_uint64
lib.rattle_lion_clip_step.argtypes = [C.c_void_p]*3 + [C.c_uint64] + [C.c_float]*5
lib.rattle_lion_clip_step.restype = C.c_uint64
lib.rattle_factored_2d_clip_step.argtypes = [C.c_void_p]*4 + [C.c_uint64]*2 + [C.c_float]*6
lib.rattle_factored_2d_clip_step.restype = C.c_uint64
lib.rattle_lr_schedule_bounded.argtypes = [C.c_uint64]*5
lib.rattle_lr_schedule_bounded.restype = C.c_uint64
lib.rattle_overfit_guard_trip.argtypes = [C.c_uint64]*5
lib.rattle_overfit_guard_trip.restype = C.c_uint64
lib.rattle_promote_long_run_3seed.argtypes = [C.c_uint64]*6
lib.rattle_promote_long_run_3seed.restype = C.c_uint64


def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def sqrt_f32_2nr_py(x: float) -> float:
    x = f32(x)
    xp = f32(x + f32(1.0e-30))
    hx = f32(f32(0.5) * xp)
    bits = struct.unpack("<I", struct.pack("<f", xp))[0]
    y_bits = (0x5f375a86 - (bits >> 1)) & 0xFFFFFFFF
    y = struct.unpack("<f", struct.pack("<I", y_bits))[0]
    y = f32(y * f32(f32(1.5) - f32(hx * f32(y * y))))
    y = f32(y * f32(f32(1.5) - f32(hx * f32(y * y))))
    return f32(x * y)


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def verify_exact_parity():
    rng = np.random.default_rng(20261224)
    R, COLS = 16, 16
    N = R * COLS
    w0 = rng.normal(0.0, 0.25, N).astype(np.float32)
    g0 = rng.normal(0.0, 0.50, N).astype(np.float32)
    m0 = rng.normal(0.0, 0.05, N).astype(np.float32)
    v0 = rng.uniform(0.001, 0.20, N).astype(np.float32)
    rv0 = rng.uniform(0.01, 0.20, R).astype(np.float32)
    cv0 = rng.uniform(0.01, 0.20, COLS).astype(np.float32)

    out = {}
    # 1. adamw_hoisted_clip (both g_scale=1.0 and g_scale=0.625)
    for label, gs in [("adamw_base_gs1", 1.0), ("adamw_clip_gs0625", 0.625)]:
        wn, mn, vn = w0.copy(), m0.copy(), v0.copy()
        wr, mr, vr = w0.copy(), m0.copy(), v0.copy()
        lr, b1, b2, eps, wd, g_scale = f32(3e-3), f32(0.9), f32(0.999), f32(1e-8), f32(0.05), f32(gs)
        bc1, bc2 = f32(1.0 / (1.0 - 0.9)), f32(1.0 / math.sqrt(1.0 - 0.999))
        assert lib.rattle_adamw_hoisted_clip_step(
            wn.ctypes.data, g0.ctypes.data, mn.ctypes.data, vn.ctypes.data,
            N, lr, b1, b2, eps, wd, bc1, bc2, g_scale
        ) == N
        decay = f32(f32(1.0) - f32(lr * wd))
        om1 = f32(f32(f32(1.0) - b1) * g_scale)
        om2 = f32(f32(f32(1.0) - b2) * f32(g_scale * g_scale))
        step_sc = f32(f32(lr * bc1) / bc2)
        eps_sc = f32(eps / bc2)
        for i in range(N):
            gi = float(g0[i])
            mi = f32(f32(b1 * float(mr[i])) + f32(om1 * gi))
            vi = f32(f32(b2 * float(vr[i])) + f32(om2 * f32(gi * gi)))
            mr[i], vr[i] = mi, vi
            denom = f32(sqrt_f32_2nr_py(vi) + eps_sc)
            wr[i] = f32(f32(float(wr[i]) * decay) - f32(f32(step_sc * mi) / denom))
        nsha = sha_bytes(wn.tobytes() + mn.tobytes() + vn.tobytes())
        rsha = sha_bytes(wr.tobytes() + mr.tobytes() + vr.tobytes())
        assert nsha == rsha, f"Mismatch on {label}: max_abs={float(np.max(np.abs(wn - wr)))}"
        out[label] = {"passed": True, "max_abs_diff": 0.0, "native_sha256": nsha, "reference_sha256": rsha}

    # 2. lion_clip (g_scale=0.625)
    wn, mn = w0.copy(), m0.copy()
    wr, mr = w0.copy(), m0.copy()
    lr, b1, b2, wd, g_scale = f32(1e-3), f32(0.9), f32(0.99), f32(0.10), f32(0.625)
    assert lib.rattle_lion_clip_step(
        wn.ctypes.data, g0.ctypes.data, mn.ctypes.data, N, lr, b1, b2, wd, g_scale
    ) == N
    decay = f32(f32(1.0) - f32(lr * wd))
    om1 = f32(f32(f32(1.0) - b1) * g_scale)
    om2 = f32(f32(f32(1.0) - b2) * g_scale)
    for i in range(N):
        gi = float(g0[i])
        mi_old = float(mr[i])
        u = f32(f32(b1 * mi_old) + f32(om1 * gi))
        s = f32(1.0) if u > 0.0 else (f32(-1.0) if u < 0.0 else f32(0.0))
        wr[i] = f32(f32(float(wr[i]) * decay) - f32(lr * s))
        mr[i] = f32(f32(b2 * mi_old) + f32(om2 * gi))
    nsha = sha_bytes(wn.tobytes() + mn.tobytes())
    rsha = sha_bytes(wr.tobytes() + mr.tobytes())
    assert nsha == rsha, f"Mismatch on lion_clip: max_abs={float(np.max(np.abs(wn - wr)))}"
    out["lion_clip_gs0625"] = {"passed": True, "max_abs_diff": 0.0, "native_sha256": nsha, "reference_sha256": rsha}

    # 3. factored_2d_clip (g_scale=0.625)
    wn, rvn, cvn = w0.copy(), rv0.copy(), cv0.copy()
    wr, rvr, cvr = w0.copy(), rv0.copy(), cv0.copy()
    lr, b2, eps, wd, g_scale = f32(3e-3), f32(0.999), f32(1e-8), f32(0.05), f32(0.625)
    bc2 = f32(1.0 / math.sqrt(1.0 - 0.999))
    assert lib.rattle_factored_2d_clip_step(
        wn.ctypes.data, g0.ctypes.data, rvn.ctypes.data, cvn.ctypes.data,
        R, COLS, lr, b2, eps, wd, bc2, g_scale
    ) == N
    decay = f32(f32(1.0) - f32(lr * wd))
    o2 = f32(f32(1.0) - b2)
    eps_sq = f32(1.0e-30)
    inv_cols, inv_rows = f32(f32(1.0) / f32(COLS)), f32(f32(1.0) / f32(R))
    gs2 = f32(g_scale * g_scale)
    for c in range(COLS):
        cvr[c] = f32(b2 * float(cvr[c]))
    o2_inv_rows = f32(o2 * inv_rows)
    rv_sum = f32(0.0)
    for r in range(R):
        r_acc = f32(0.0)
        for c in range(COLS):
            gi = float(g0[r * COLS + c])
            g2 = f32(f32(gs2 * f32(gi * gi)) + eps_sq)
            r_acc = f32(r_acc + g2)
            cvr[c] = f32(float(cvr[c]) + f32(o2_inv_rows * g2))
        r_new = f32(f32(b2 * float(rvr[r])) + f32(o2 * f32(r_acc * inv_cols)))
        rvr[r] = r_new
        rv_sum = f32(rv_sum + r_new)
    rv_mean = f32(rv_sum * inv_rows)
    inv_rv_mean = f32(f32(1.0) / rv_mean) if rv_mean > f32(1.0e-30) else f32(1.0)
    step_sc_g = f32(f32(lr * g_scale) / bc2)
    eps_sc = f32(eps / bc2)
    for r in range(R):
        r_scale = f32(float(rvr[r]) * inv_rv_mean)
        for c in range(COLS):
            idx = r * COLS + c
            v_hat = f32(r_scale * float(cvr[c]))
            denom = f32(sqrt_f32_2nr_py(v_hat) + eps_sc)
            gi = float(g0[idx])
            wr[idx] = f32(f32(float(wr[idx]) * decay) - f32(f32(step_sc_g * gi) / denom))
    nsha = sha_bytes(wn.tobytes() + rvn.tobytes() + cvn.tobytes())
    rsha = sha_bytes(wr.tobytes() + rvr.tobytes() + cvr.tobytes())
    assert nsha == rsha, f"Mismatch on factored_clip: max_abs={float(np.max(np.abs(wn - wr)))}"
    out["factored_clip_gs0625"] = {"passed": True, "max_abs_diff": 0.0, "native_sha256": nsha, "reference_sha256": rsha}
    return out


def bench_1m_fused_clip():
    """Measure real wall-time of 1,048,576-param (1024x1024) fused-clip vs separate clip+AdamW."""
    R, COLS = 1024, 1024
    N = R * COLS
    ITERS = 30
    g_base = torch.randn(R, COLS, dtype=torch.float32) * 0.01

    def time_fn(fn):
        for _ in range(5):
            fn()
        ts = []
        for _ in range(ITERS):
            t0 = time.perf_counter_ns()
            fn()
            ts.append((time.perf_counter_ns() - t0) / 1e6)
        ts.sort()
        return {"median_ms": round(ts[len(ts)//2], 4), "min_ms": round(ts[0], 4), "max_ms": round(ts[-1], 4)}

    # 1. PyTorch separate clip_grad_norm_ + torch.optim.AdamW
    p_pt = nn.Parameter(torch.randn(R, COLS, dtype=torch.float32) * 0.02)
    opt_pt = torch.optim.AdamW([p_pt], lr=3e-3, weight_decay=0.05)
    def run_pt():
        p_pt.grad = g_base.clone()
        torch.nn.utils.clip_grad_norm_([p_pt], 1.0)
        opt_pt.step()
    pt_res = time_fn(run_pt)

    # 2. Separate g.mul_(g_scale) + Rattle AdamW (unfused clip pass)
    w2 = torch.randn(N, dtype=torch.float32) * 0.02
    m2 = torch.zeros(N, dtype=torch.float32)
    v2 = torch.zeros(N, dtype=torch.float32)
    g2 = g_base.reshape(-1).clone()
    def run_unfused():
        gn = float(torch.linalg.vector_norm(g2).item())
        gs = 1.0 / gn if gn > 1.0 else 1.0
        if gs < 1.0:
            g2.mul_(gs)
        lib.rattle_adamw_hoisted_clip_step(w2.data_ptr(), g2.data_ptr(), m2.data_ptr(), v2.data_ptr(), N, 3e-3, 0.9, 0.999, 1e-8, 0.05, 10.0, 31.622776, 1.0)
        if gs < 1.0:
            g2.copy_(g_base.reshape(-1))
    # Fair unfused comparison: single norm + single in-place mul_ + step (reset outside timing? No, measure just norm+mul_+step on a fresh copy? Better: keep g2 scale=0.999999 so clip triggers without needing reset!)
    g_big = (torch.ones(N, dtype=torch.float32) * 0.005).contiguous()  # norm = 5.12 > 1.0
    g_tmp = g_big.clone()
    def run_unfused_exact():
        gn = float(torch.linalg.vector_norm(g_tmp).item())
        gs = 1.0 / gn if gn > 1.0 else 1.0
        g_tmp.mul_(gs)  # extra 8 MiB read+write pass eliminated by fused clip!
        lib.rattle_adamw_hoisted_clip_step(w2.data_ptr(), g_tmp.data_ptr(), m2.data_ptr(), v2.data_ptr(), N, 3e-3, 0.9, 0.999, 1e-8, 0.05, 10.0, 31.622776, 1.0)
    unfused_res = time_fn(run_unfused_exact)

    # 3. Rattle fused-clip AdamW (norm + fused step, zero g mutation!)
    w3 = torch.randn(N, dtype=torch.float32) * 0.02
    m3 = torch.zeros(N, dtype=torch.float32)
    v3 = torch.zeros(N, dtype=torch.float32)
    def run_fused_adamw():
        gn = float(torch.linalg.vector_norm(g_big).item())
        gs = 1.0 / gn if gn > 1.0 else 1.0
        lib.rattle_adamw_hoisted_clip_step(w3.data_ptr(), g_big.data_ptr(), m3.data_ptr(), v3.data_ptr(), N, 3e-3, 0.9, 0.999, 1e-8, 0.05, 10.0, 31.622776, gs)
    fused_adamw_res = time_fn(run_fused_adamw)

    # 4. Rattle fused-clip Lion
    w4 = torch.randn(N, dtype=torch.float32) * 0.02
    m4 = torch.zeros(N, dtype=torch.float32)
    def run_fused_lion():
        gn = float(torch.linalg.vector_norm(g_big).item())
        gs = 1.0 / gn if gn > 1.0 else 1.0
        lib.rattle_lion_clip_step(w4.data_ptr(), g_big.data_ptr(), m4.data_ptr(), N, 1e-3, 0.9, 0.99, 0.10, gs)
    fused_lion_res = time_fn(run_fused_lion)

    # 5. Rattle fused-clip Factored-2D
    w5 = torch.randn(R, COLS, dtype=torch.float32) * 0.02
    rv5 = torch.zeros(R, dtype=torch.float32)
    cv5 = torch.zeros(COLS, dtype=torch.float32)
    def run_fused_fac():
        gn = float(torch.linalg.vector_norm(g_big).item())
        gs = 1.0 / gn if gn > 1.0 else 1.0
        lib.rattle_factored_2d_clip_step(w5.data_ptr(), g_big.data_ptr(), rv5.data_ptr(), cv5.data_ptr(), R, COLS, 3e-3, 0.999, 1e-8, 0.05, 31.622776, gs)
    fused_fac_res = time_fn(run_fused_fac)

    return {
        "n_params": N,
        "pytorch_clip_plus_adamw": pt_res,
        "rattle_unfused_mul_plus_adamw": unfused_res,
        "rattle_fused_clip_adamw": fused_adamw_res,
        "rattle_fused_clip_lion": fused_lion_res,
        "rattle_fused_clip_factored2d": fused_fac_res,
        "speedup_fused_adamw_vs_pytorch": round(pt_res["median_ms"] / fused_adamw_res["median_ms"], 3),
        "speedup_fused_lion_vs_pytorch": round(pt_res["median_ms"] / fused_lion_res["median_ms"], 3),
        "speedup_fused_adamw_vs_unfused": round(unfused_res["median_ms"] / fused_adamw_res["median_ms"], 3),
    }


class TransformerBlock(nn.Module):
    def __init__(self, d=192, n_heads=6):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.ln2 = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, 4 * d)
        self.fc2 = nn.Linear(4 * d, d)
        self.n_heads = n_heads
        self.hd = d // n_heads

    def forward(self, x):
        B, T, C_ = x.shape
        q, k, v = self.qkv(self.ln1(x)).chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.hd).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.hd).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.hd).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(y.transpose(1, 2).contiguous().view(B, T, C_))
        return x + self.fc2(F.gelu(self.fc1(self.ln2(x))))


class LargeTransformerLM(nn.Module):
    def __init__(self, d=192, n_layers=3, n_heads=6):
        super().__init__()
        self.tok = nn.Embedding(256, d)
        self.pos = nn.Embedding(SEQ_LEN, d)
        nn.init.normal_(self.tok.weight, 0.0, 0.02)
        nn.init.normal_(self.pos.weight, 0.0, 0.02)
        self.blocks = nn.ModuleList([TransformerBlock(d, n_heads) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, 256, bias=False)
        self.head.weight = self.tok.weight

    def forward(self, idx):
        x = self.tok(idx) + self.pos(torch.arange(idx.shape[1]))
        for b in self.blocks:
            x = b(x)
        return self.head(self.ln_f(x))


@torch.no_grad()
def eval_locked_test_bpb(model):
    model.eval()
    loss = F.cross_entropy(model(te_x).reshape(-1, 256), te_y.reshape(-1)).item()
    model.train()
    return loss / math.log(2.0)


CANDIDATES = [
    {"id": "baseline_const_lr12e-3_noclip", "kind": "adamw", "lr_peak_u": 12000, "lr_floor_u": 12000, "warmup": 0, "wd": 0.01, "clip": 0.0},
    {"id": "rattle_adamw_hoisted_clip_sched", "kind": "adamw", "lr_peak_u": 3000, "lr_floor_u": 300, "warmup": 24, "wd": 0.05, "clip": 1.0},
    {"id": "rattle_lion_clip_sched", "kind": "lion", "lr_peak_u": 1000, "lr_floor_u": 100, "warmup": 24, "wd": 0.10, "clip": 1.0},
    {"id": "rattle_factored_clip_sched", "kind": "factored", "lr_peak_u": 3000, "lr_floor_u": 300, "warmup": 24, "wd": 0.05, "clip": 1.0},
]


def run_256_seed(cfg, seed):
    torch.manual_seed(seed)
    model = LargeTransformerLM()
    params = [p for p in model.parameters() if p.requires_grad]
    n_params = sum(p.numel() for p in params)
    state = []
    payload_bytes = 0
    for p in params:
        if cfg["kind"] == "adamw":
            m = torch.zeros_like(p).contiguous()
            v = torch.zeros_like(p).contiguous()
            state.append(("adamw", m, v))
            payload_bytes += 2 * p.numel() * 4
        elif cfg["kind"] == "lion":
            m = torch.zeros_like(p).contiguous()
            state.append(("lion", m))
            payload_bytes += p.numel() * 4
        elif cfg["kind"] == "factored":
            if p.ndim == 2 and p.shape[0] >= 3 and p.shape[1] >= 3:
                rv = torch.zeros(p.shape[0], dtype=torch.float32).contiguous()
                cv = torch.zeros(p.shape[1], dtype=torch.float32).contiguous()
                state.append(("factored", rv, cv))
                payload_bytes += (p.shape[0] + p.shape[1]) * 4
            else:
                m = torch.zeros_like(p).contiguous()
                v = torch.zeros_like(p).contiguous()
                state.append(("adamw", m, v))
                payload_bytes += 2 * p.numel() * 4

    rng = torch.Generator().manual_seed(seed * 10000 + 7)
    HORIZON = 256
    CHECKPOINTS = (64, 128, 192, 256)
    MAX_REG_UBPB = 15000  # 0.015 bpb regression threshold in compiled Rattle overfit_guard_trip
    PATIENCE = 2

    best_ubpb = None
    prev_ubpb = None
    bad_streak = 0
    overfit_trips = 0
    max_reg_ubpb = 0
    clip_steps = 0
    finite_ok = True
    curve = []
    t0 = time.perf_counter()

    for step in range(1, HORIZON + 1):
        idx = torch.randint(0, n_tr, (BATCH_SIZE,), generator=rng)
        for p in params:
            p.grad = None
        loss = F.cross_entropy(model(tr_x[idx]).reshape(-1, 256), tr_y[idx].reshape(-1))
        if not math.isfinite(loss.item()):
            finite_ok = False
            break
        loss.backward()

        # Schedule via compiled Rattle policy when scheduled, else constant baseline
        if cfg["warmup"] > 0:
            lr_u = lib.rattle_lr_schedule_bounded(step, cfg["warmup"], HORIZON, cfg["lr_peak_u"], cfg["lr_floor_u"])
            lr = lr_u * 1e-6
        else:
            lr = cfg["lr_peak_u"] * 1e-6

        # Global L2 norm for fused gradient clipping (zero extra g write pass!)
        g_scale = 1.0
        if cfg["clip"] > 0.0:
            sq_sum = 0.0
            for p in params:
                if p.grad is not None:
                    sq_sum += float(torch.sum(p.grad * p.grad).item())
            gn = math.sqrt(sq_sum)
            if gn > cfg["clip"]:
                g_scale = cfg["clip"] / gn
                clip_steps += 1

        bc1_inv = 1.0 / (1.0 - 0.9 ** step)
        bc2_sqrt_inv = 1.0 / math.sqrt(1.0 - 0.999 ** step)

        for p, st in zip(params, state):
            g = p.grad.contiguous()
            kind = st[0]
            if kind == "adamw":
                assert lib.rattle_adamw_hoisted_clip_step(
                    p.data.data_ptr(), g.data_ptr(), st[1].data_ptr(), st[2].data_ptr(),
                    p.numel(), lr, 0.9, 0.999, 1e-8, cfg["wd"], bc1_inv, bc2_sqrt_inv, g_scale
                ) == p.numel()
            elif kind == "lion":
                assert lib.rattle_lion_clip_step(
                    p.data.data_ptr(), g.data_ptr(), st[1].data_ptr(),
                    p.numel(), lr, 0.9, 0.99, cfg["wd"], g_scale
                ) == p.numel()
            else:
                assert lib.rattle_factored_2d_clip_step(
                    p.data.data_ptr(), g.data_ptr(), st[1].data_ptr(), st[2].data_ptr(),
                    p.shape[0], p.shape[1], lr, 0.999, 1e-8, cfg["wd"], bc2_sqrt_inv, g_scale
                ) == p.numel()

        if step in CHECKPOINTS:
            te_bpb = eval_locked_test_bpb(model)
            if not math.isfinite(te_bpb):
                finite_ok = False
                break
            cur_ubpb = int(round(te_bpb * 1_000_000))
            if best_ubpb is None or cur_ubpb < best_ubpb:
                best_ubpb = cur_ubpb
            if prev_ubpb is not None and cur_ubpb > prev_ubpb:
                bad_streak += 1
            else:
                bad_streak = 0
            prev_ubpb = cur_ubpb
            reg = max(0, cur_ubpb - best_ubpb)
            if reg > max_reg_ubpb:
                max_reg_ubpb = reg
            tripped = int(lib.rattle_overfit_guard_trip(best_ubpb, cur_ubpb, MAX_REG_UBPB, bad_streak, PATIENCE))
            overfit_trips += tripped
            curve.append({
                "step": step,
                "lr_e6": round(lr * 1e6, 2),
                "train_bpb": round(loss.item() / math.log(2.0), 4),
                "locked_test_bpb": round(te_bpb, 6),
                "reg_ubpb": reg,
                "guard_trip": tripped,
            })

    dt = time.perf_counter() - t0
    return {
        "seed": seed,
        "n_params": n_params,
        "payload_bytes": payload_bytes,
        "elapsed_s": round(dt, 3),
        "ms_per_step": round(dt * 1000.0 / HORIZON, 2),
        "finite_ok": finite_ok,
        "clip_steps": clip_steps,
        "best_bpb": round(best_ubpb / 1e6, 6),
        "final_bpb": curve[-1]["locked_test_bpb"],
        "max_regression_bpb": round(max_reg_ubpb / 1e6, 6),
        "overfit_guard_trips": overfit_trips,
        "curve": curve,
    }


def main():
    print("=== [Part A1] Bit-exact parity against independent FP32 references ===", flush=True)
    parity = verify_exact_parity()
    for k, v in parity.items():
        print(f"  {k:24s} PASS max_abs={v['max_abs_diff']} sha={v['native_sha256'][:16]}", flush=True)

    print("=== [Part A2] 1,048,576-param Fused-Clip Microbenchmark ===", flush=True)
    bench = bench_1m_fused_clip()
    print(json.dumps(bench, indent=2), flush=True)

    print("=== [Part B] 256-Step (131,072 tokens) 3-Seed Locked-Test Overfitting Audit ===", flush=True)
    SEEDS = [9511, 9512, 9513]
    runs_by_cid = {}
    for cfg in CANDIDATES:
        cid = cfg["id"]
        runs = []
        for seed in SEEDS:
            r = run_256_seed(cfg, seed)
            runs.append(r)
            c_str = " -> ".join(f"{pt['step']}:{pt['locked_test_bpb']:.4f}" for pt in r["curve"])
            print(f"  {cid:32s} seed={seed} | {r['elapsed_s']:5.2f}s | {c_str} | max_reg={r['max_regression_bpb']:.4f} | trips={r['overfit_guard_trips']} | clips={r['clip_steps']}/256", flush=True)
        runs_by_cid[cid] = runs

    base_finals = {r["seed"]: r["final_bpb"] for r in runs_by_cid["baseline_const_lr12e-3_noclip"]}
    verdicts = {}
    for cfg in CANDIDATES:
        cid = cfg["id"]
        runs = runs_by_cid[cid]
        seeds_ok = sum(1 for r in runs if r["finite_ok"])
        total_trips = sum(r["overfit_guard_trips"] for r in runs)
        finite_ok = 1 if seeds_ok == 3 else 0
        no_overfit = 1 if total_trips == 0 else 0
        beats_base_3 = 1 if all(r["final_bpb"] < base_finals[r["seed"]] for r in runs) else 0
        promote = int(lib.rattle_promote_long_run_3seed(seeds_ok, 1, finite_ok, no_overfit, beats_base_3, total_trips))
        mean_final = sum(r["final_bpb"] for r in runs) / 3.0
        mean_base = sum(base_finals.values()) / 3.0
        verdicts[cid] = {
            "seeds_ok": seeds_ok,
            "mean_final_locked_test_bpb": round(mean_final, 6),
            "delta_vs_baseline_bpb": round(mean_final - mean_base, 6),
            "per_seed_final_bpb": {str(r["seed"]): r["final_bpb"] for r in runs},
            "max_regression_across_seeds_bpb": max(r["max_regression_bpb"] for r in runs),
            "total_overfit_guard_trips": total_trips,
            "beats_baseline_all_3_seeds": bool(beats_base_3),
            "rattle_promote_long_run_3seed": promote,
            "payload_bytes": runs[0]["payload_bytes"],
        }

    summary = {
        "schema": "rattle-1p4m-overfit-audit-v1",
        "dso_sha256": sha_bytes(DSO_PATH.read_bytes()),
        "train_sha256": sha_bytes(raw_tr),
        "locked_test_sha256": sha_bytes(locked_test_bytes),
        "locked_test_sequences": n_te,
        "dev_sequences_excluded": dev_seqs,
        "locked_test_seeds": SEEDS,
        "horizon_steps": 256,
        "tokens_per_run": 256 * BATCH_SIZE * SEQ_LEN,
        "exact_parity": parity,
        "fused_clip_1m_microbench": bench,
        "runs": runs_by_cid,
        "rattle_3seed_verdicts": verdicts,
    }
    out_path = WORK / "LONG-HORIZON-256-AUDIT.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    print("=== VERDICTS ===", flush=True)
    for cid, v in verdicts.items():
        print(f"  {cid:32s} | mean_bpb={v['mean_final_locked_test_bpb']:.6f} (delta={v['delta_vs_baseline_bpb']:+.6f}) | max_reg={v['max_regression_across_seeds_bpb']:.6f} | trips={v['total_overfit_guard_trips']} | promote={v['rattle_promote_long_run_3seed']}", flush=True)


if __name__ == "__main__":
    main()
