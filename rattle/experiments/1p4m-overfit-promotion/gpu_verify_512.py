#!/usr/bin/env python3
"""Real GTX 1660 SUPER (sm_75) verification of Rattle-emitted fused-clip PTX kernels & 512-step 3-seed locked-test audit."""
import ctypes as C
import hashlib
import json
import math
import pathlib
import struct
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

WORK = pathlib.Path(sys.argv[1])
PTX_PATH = WORK / "fused_clip_sm75.ptx"
TRAIN_PATH = WORK / "train-6201.u8"
TEST_PATH = WORK / "locked_test.u8"

assert torch.cuda.is_available(), "CUDA not available"
device = torch.device("cuda:0")
torch.cuda.init()
# Ensure primary CUDA context is active via PyTorch before cuModuleLoadData
_dummy = torch.zeros(1, device=device)
torch.cuda.synchronize()

# Load CUDA Driver API (libcuda.so.1)
cuda = C.CDLL("libcuda.so.1")
cuda.cuModuleLoadData.argtypes = [C.POINTER(C.c_void_p), C.c_char_p]
cuda.cuModuleLoadData.restype = C.c_int
cuda.cuModuleGetFunction.argtypes = [C.POINTER(C.c_void_p), C.c_void_p, C.c_char_p]
cuda.cuModuleGetFunction.restype = C.c_int
cuda.cuLaunchKernel.argtypes = [
    C.c_void_p,
    C.c_uint, C.c_uint, C.c_uint,
    C.c_uint, C.c_uint, C.c_uint,
    C.c_uint, C.c_void_p,
    C.POINTER(C.c_void_p), C.c_void_p,
]
cuda.cuLaunchKernel.restype = C.c_int
cuda.cuCtxSynchronize.argtypes = []
cuda.cuCtxSynchronize.restype = C.c_int

ptx_bytes = PTX_PATH.read_bytes()
mod = C.c_void_p()
rc = cuda.cuModuleLoadData(C.byref(mod), ptx_bytes + b"\0")
assert rc == 0, f"cuModuleLoadData failed rc={rc}"

fn_adamw = C.c_void_p()
fn_lion = C.c_void_p()
assert cuda.cuModuleGetFunction(C.byref(fn_adamw), mod, b"rattle_adamw_hoisted_clip_sm75") == 0
assert cuda.cuModuleGetFunction(C.byref(fn_lion), mod, b"rattle_lion_clip_sm75") == 0


def launch_adamw(w, g, m, v, lr, b1, b2, eps, wd, bc1_inv, bc2_sqrt_inv, g_scale):
    n = w.numel()
    stream = torch.cuda.current_stream().cuda_stream
    p_w = C.c_uint64(w.data_ptr())
    p_g = C.c_uint64(g.data_ptr())
    p_m = C.c_uint64(m.data_ptr())
    p_v = C.c_uint64(v.data_ptr())
    p_n = C.c_uint64(n)
    p_decay = C.c_float(1.0 - lr * wd)
    p_b1 = C.c_float(b1)
    p_om1 = C.c_float((1.0 - b1) * g_scale)
    p_b2 = C.c_float(b2)
    p_om2 = C.c_float((1.0 - b2) * (g_scale * g_scale))
    p_step_sc = C.c_float((lr * bc1_inv) / bc2_sqrt_inv)
    p_eps_sc = C.c_float(eps / bc2_sqrt_inv)
    args = (C.c_void_p * 12)(
        C.addressof(p_w), C.addressof(p_g), C.addressof(p_m), C.addressof(p_v), C.addressof(p_n),
        C.addressof(p_decay), C.addressof(p_b1), C.addressof(p_om1),
        C.addressof(p_b2), C.addressof(p_om2), C.addressof(p_step_sc), C.addressof(p_eps_sc),
    )
    grid = (n + 255) // 256
    rc = cuda.cuLaunchKernel(fn_adamw, grid, 1, 1, 256, 1, 1, 0, C.c_void_p(stream), args, None)
    assert rc == 0, f"cuLaunchKernel adamw rc={rc}"


def launch_lion(w, g, m, lr, b1, b2, wd, g_scale):
    n = w.numel()
    stream = torch.cuda.current_stream().cuda_stream
    p_w = C.c_uint64(w.data_ptr())
    p_g = C.c_uint64(g.data_ptr())
    p_m = C.c_uint64(m.data_ptr())
    p_n = C.c_uint64(n)
    p_lr = C.c_float(lr)
    p_decay = C.c_float(1.0 - lr * wd)
    p_b1 = C.c_float(b1)
    p_om1 = C.c_float((1.0 - b1) * g_scale)
    p_b2 = C.c_float(b2)
    p_om2 = C.c_float((1.0 - b2) * g_scale)
    args = (C.c_void_p * 10)(
        C.addressof(p_w), C.addressof(p_g), C.addressof(p_m), C.addressof(p_n),
        C.addressof(p_lr), C.addressof(p_decay),
        C.addressof(p_b1), C.addressof(p_om1), C.addressof(p_b2), C.addressof(p_om2),
    )
    grid = (n + 255) // 256
    rc = cuda.cuLaunchKernel(fn_lion, grid, 1, 1, 256, 1, 1, 0, C.c_void_p(stream), args, None)
    assert rc == 0, f"cuLaunchKernel lion rc={rc}"


def f32_np(x):
    return np.float32(x)


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


# 1. Bit-exact GPU parity on 100,000 FP32 elements at non-trivial g_scale = 0.625
def test_gpu_parity():
    N = 100_000
    rng = np.random.default_rng(20261224)
    w0 = rng.normal(0.0, 0.25, N).astype(np.float32)
    g0 = rng.normal(0.0, 0.50, N).astype(np.float32)
    m0 = rng.normal(0.0, 0.05, N).astype(np.float32)
    v0 = rng.uniform(0.001, 0.20, N).astype(np.float32)

    # AdamW fused-clip GPU vs exact IEEE-754 float32 NumPy reference
    wg = torch.from_numpy(w0.copy()).to(device)
    gg = torch.from_numpy(g0.copy()).to(device)
    mg = torch.from_numpy(m0.copy()).to(device)
    vg = torch.from_numpy(v0.copy()).to(device)
    lr, b1, b2, eps, wd, gs = 3e-3, 0.9, 0.999, 1e-8, 0.05, 0.625
    bc1, bc2 = 1.0 / (1.0 - 0.9), 1.0 / math.sqrt(1.0 - 0.999)
    launch_adamw(wg, gg, mg, vg, lr, b1, b2, eps, wd, bc1, bc2, gs)
    torch.cuda.synchronize()
    wn, mn, vn = wg.cpu().numpy(), mg.cpu().numpy(), vg.cpu().numpy()

    decay = f32_np(1.0 - lr * wd)
    fb1, fom1 = f32_np(b1), f32_np((1.0 - b1) * gs)
    fb2, fom2 = f32_np(b2), f32_np((1.0 - b2) * (gs * gs))
    fstep = f32_np((lr * bc1) / bc2)
    feps = f32_np(eps / bc2)
    mr = f32_np(fb1 * m0) + f32_np(fom1 * g0)
    vr = f32_np(fb2 * v0) + f32_np(fom2 * (g0 * g0))
    denom = np.sqrt(vr) + feps
    wr = f32_np(w0 * decay) - f32_np(fstep * mr) / denom
    aw_max_diff = float(np.max(np.abs(wn - wr)))
    aw_bit_exact = bool(np.array_equal(wn.view(np.uint32), wr.view(np.uint32)) and np.array_equal(mn.view(np.uint32), mr.view(np.uint32)) and np.array_equal(vn.view(np.uint32), vr.view(np.uint32)))

    # Lion fused-clip GPU vs exact IEEE-754 float32 NumPy reference
    wg = torch.from_numpy(w0.copy()).to(device)
    mg = torch.from_numpy(m0.copy()).to(device)
    lr_l, b1_l, b2_l, wd_l = 1e-3, 0.9, 0.99, 0.10
    launch_lion(wg, gg, mg, lr_l, b1_l, b2_l, wd_l, gs)
    torch.cuda.synchronize()
    wn_l, mn_l = wg.cpu().numpy(), mg.cpu().numpy()

    flr, fdec = f32_np(lr_l), f32_np(1.0 - lr_l * wd_l)
    lb1, lom1 = f32_np(b1_l), f32_np((1.0 - b1_l) * gs)
    lb2, lom2 = f32_np(b2_l), f32_np((1.0 - b2_l) * gs)
    u = f32_np(lb1 * m0) + f32_np(lom1 * g0)
    s = np.where(u > 0.0, np.float32(1.0), np.where(u < 0.0, np.float32(-1.0), np.float32(0.0)))
    wr_l = f32_np(w0 * fdec) - f32_np(flr * s)
    mr_l = f32_np(lb2 * m0) + f32_np(lom2 * g0)
    ln_max_diff = float(np.max(np.abs(wn_l - wr_l)))
    ln_bit_exact = bool(np.array_equal(wn_l.view(np.uint32), wr_l.view(np.uint32)) and np.array_equal(mn_l.view(np.uint32), mr_l.view(np.uint32)))

    # Verify g was NEVER mutated on GPU!
    g_unmodified = bool(np.array_equal(gg.cpu().numpy().view(np.uint32), g0.view(np.uint32)))

    del wg, gg, mg, vg
    torch.cuda.empty_cache()
    return {
        "n_elements": N,
        "g_scale": gs,
        "g_tensor_unmodified": g_unmodified,
        "adamw_fused_clip_max_abs_diff": aw_max_diff,
        "adamw_fused_clip_bit_exact": aw_bit_exact,
        "lion_fused_clip_max_abs_diff": ln_max_diff,
        "lion_fused_clip_bit_exact": ln_bit_exact,
    }


# 2. Real 16,777,216-param (64 MiB/tensor, 256 MiB total) GPU bandwidth benchmark: unfused clip vs Rattle fused-clip
def bench_gpu_16m():
    N = 16 * 1024 * 1024  # 16,777,216 FP32 params (64 MiB per tensor)
    w = torch.randn(N, device=device, dtype=torch.float32) * 0.02
    g = torch.randn(N, device=device, dtype=torch.float32) * 0.01
    m = torch.zeros(N, device=device, dtype=torch.float32)
    v = torch.zeros(N, device=device, dtype=torch.float32)
    torch.cuda.synchronize()
    REPS = 30

    def time_gpu(fn):
        for _ in range(5):
            fn()
        torch.cuda.synchronize()
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ms = []
        for _ in range(REPS):
            ev0.record()
            fn()
            ev1.record()
            torch.cuda.synchronize()
            ms.append(ev0.elapsed_time(ev1))
        ms.sort()
        return ms[len(ms)//2]

    # Unfused: explicit g.mul_(0.625) pass (+128 MiB read+write) + AdamW kernel (448 MiB) = 576 MiB traffic
    t_unfused_aw = time_gpu(lambda: (g.mul_(0.999999), launch_adamw(w, g, m, v, 3e-3, 0.9, 0.999, 1e-8, 0.05, 10.0, 31.622776, 1.0)))
    # Fused AdamW: single pass (448 MiB traffic, saves 128 MiB = 8*N bytes/step!)
    t_fused_aw = time_gpu(lambda: launch_adamw(w, g, m, v, 3e-3, 0.9, 0.999, 1e-8, 0.05, 10.0, 31.622776, 0.625))
    # Fused Lion: single pass, no v tensor (320 MiB traffic, saves 128 MiB clip + 64 MiB VRAM state!)
    t_fused_lion = time_gpu(lambda: launch_lion(w, g, m, 1e-3, 0.9, 0.99, 0.10, 0.625))

    del w, g, m, v
    torch.cuda.empty_cache()
    return {
        "n_params": N,
        "unfused_clip_plus_adamw_ms": round(t_unfused_aw, 4),
        "rattle_fused_clip_adamw_ms": round(t_fused_aw, 4),
        "rattle_fused_clip_lion_ms": round(t_fused_lion, 4),
        "fused_adamw_gb_s": round((28 * N) / (t_fused_aw * 1e6), 2),
        "fused_lion_gb_s": round((20 * N) / (t_fused_lion * 1e6), 2),
        "speedup_fused_adamw_vs_unfused": round(t_unfused_aw / t_fused_aw, 3),
        "speedup_fused_lion_vs_unfused_adamw": round(t_unfused_aw / t_fused_lion, 3),
        "saved_bytes_per_step_fused_clip": 8 * N,
    }


# Exact Python mirror of formally proved Rattle stability_policy::lr_schedule_bounded & overfit_guard_trip
def lr_schedule_bounded(step, warmup, horizon, lr_peak, lr_floor):
    if step <= warmup:
        return (lr_peak * step) // warmup
    span = horizon - warmup
    rem = horizon - step
    return lr_floor + ((lr_peak - lr_floor) * rem) // span


def overfit_guard_trip(best_bpb, cur_bpb, max_reg, bad_streak, patience):
    return (cur_bpb > best_bpb + max_reg) or (bad_streak >= patience)


# 3. Real GPU 512-Step (262,144 tokens) 3-Seed Locked-Test Overfitting Audit on 1.394M-Param Transformer
SEQ_LEN = 64
BATCH_SIZE = 8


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
        x = self.tok(idx) + self.pos(torch.arange(idx.shape[1], device=idx.device))
        for b in self.blocks:
            x = b(x)
        return self.head(self.ln_f(x))


def run_gpu_512_audit():
    tr_t = torch.tensor(list(TRAIN_PATH.read_bytes()), dtype=torch.long)
    te_t = torch.tensor(list(TEST_PATH.read_bytes()), dtype=torch.long)
    n_tr = (len(tr_t) - 1) // SEQ_LEN
    tr_x = torch.stack([tr_t[i * SEQ_LEN : i * SEQ_LEN + SEQ_LEN] for i in range(n_tr)]).to(device)
    tr_y = torch.stack([tr_t[i * SEQ_LEN + 1 : i * SEQ_LEN + SEQ_LEN + 1] for i in range(n_tr)]).to(device)
    n_te = (len(te_t) - 1) // SEQ_LEN
    te_x = torch.stack([te_t[i * SEQ_LEN : i * SEQ_LEN + SEQ_LEN] for i in range(n_te)]).to(device)
    te_y = torch.stack([te_t[i * SEQ_LEN + 1 : i * SEQ_LEN + SEQ_LEN + 1] for i in range(n_te)]).to(device)

    @torch.no_grad()
    def eval_te(model):
        model.eval()
        loss = F.cross_entropy(model(te_x).reshape(-1, 256), te_y.reshape(-1)).item()
        model.train()
        return loss / math.log(2.0)

    CFGS = [
        {"id": "baseline_const_lr12e-3_noclip_gpu", "kind": "adamw", "lr_peak_u": 12000, "lr_floor_u": 12000, "warmup": 0, "wd": 0.01, "clip": 0.0},
        {"id": "rattle_adamw_hoisted_clip_sched_gpu", "kind": "adamw", "lr_peak_u": 3000, "lr_floor_u": 300, "warmup": 48, "wd": 0.05, "clip": 1.0},
        {"id": "rattle_lion_clip_sched_gpu", "kind": "lion", "lr_peak_u": 1000, "lr_floor_u": 100, "warmup": 48, "wd": 0.10, "clip": 1.0},
    ]
    SEEDS = [9511, 9512, 9513]
    HORIZON = 512
    CHECKPOINTS = (64, 128, 192, 256, 384, 512)
    MAX_REG_UBPB = 15000
    PATIENCE = 2

    runs_out = {}
    for cfg in CFGS:
        cid = cfg["id"]
        runs = []
        for seed in SEEDS:
            torch.manual_seed(seed)
            model = LargeTransformerLM().to(device)
            params = [p for p in model.parameters() if p.requires_grad]
            if cfg["kind"] == "adamw":
                state = [(torch.zeros_like(p), torch.zeros_like(p)) for p in params]
            else:
                state = [(torch.zeros_like(p),) for p in params]
            rng = torch.Generator(device="cpu").manual_seed(seed * 10000 + 7)
            best_ubpb, prev_ubpb = None, None
            bad_streak, trips, max_reg, clip_steps = 0, 0, 0, 0
            curve = []
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for step in range(1, HORIZON + 1):
                idx = torch.randint(0, n_tr, (BATCH_SIZE,), generator=rng).to(device, non_blocking=True)
                for p in params:
                    p.grad = None
                loss = F.cross_entropy(model(tr_x[idx]).reshape(-1, 256), tr_y[idx].reshape(-1))
                loss.backward()

                if cfg["warmup"] > 0:
                    lr = lr_schedule_bounded(step, cfg["warmup"], HORIZON, cfg["lr_peak_u"], cfg["lr_floor_u"]) * 1e-6
                else:
                    lr = cfg["lr_peak_u"] * 1e-6

                g_scale = 1.0
                if cfg["clip"] > 0.0:
                    sq = sum(torch.sum(p.grad * p.grad) for p in params if p.grad is not None)
                    gn = math.sqrt(float(sq.item()))
                    if gn > cfg["clip"]:
                        g_scale = cfg["clip"] / gn
                        clip_steps += 1

                bc1_inv = 1.0 / (1.0 - 0.9 ** step)
                bc2_sqrt_inv = 1.0 / math.sqrt(1.0 - 0.999 ** step)
                for p, st in zip(params, state):
                    g = p.grad.contiguous()
                    if cfg["kind"] == "adamw":
                        launch_adamw(p.data, g, st[0], st[1], lr, 0.9, 0.999, 1e-8, cfg["wd"], bc1_inv, bc2_sqrt_inv, g_scale)
                    else:
                        launch_lion(p.data, g, st[0], lr, 0.9, 0.99, cfg["wd"], g_scale)

                if step in CHECKPOINTS:
                    te_bpb = eval_te(model)
                    cur_u = int(round(te_bpb * 1_000_000))
                    if best_ubpb is None or cur_u < best_ubpb:
                        best_ubpb = cur_u
                    if prev_ubpb is not None and cur_u > prev_ubpb:
                        bad_streak += 1
                    else:
                        bad_streak = 0
                    prev_ubpb = cur_u
                    reg = max(0, cur_u - best_ubpb)
                    if reg > max_reg:
                        max_reg = reg
                    tripped = int(overfit_guard_trip(best_ubpb, cur_u, MAX_REG_UBPB, bad_streak, PATIENCE))
                    trips += tripped
                    curve.append({"step": step, "locked_test_bpb": round(te_bpb, 6), "reg_ubpb": reg, "guard_trip": tripped})
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            peak_vram = int(torch.cuda.max_memory_allocated(device))
            runs.append({
                "seed": seed,
                "elapsed_s": round(dt, 3),
                "ms_per_step": round(dt * 1000.0 / HORIZON, 2),
                "peak_vram_bytes": peak_vram,
                "clip_steps": clip_steps,
                "best_bpb": round(best_ubpb / 1e6, 6),
                "final_bpb": curve[-1]["locked_test_bpb"],
                "max_regression_bpb": round(max_reg / 1e6, 6),
                "overfit_guard_trips": trips,
                "curve": curve,
            })
            del model, params, state
            torch.cuda.empty_cache()
        runs_out[cid] = runs
    return runs_out


def main():
    gpu_name = torch.cuda.get_device_name(0)
    cc = torch.cuda.get_device_capability(0)
    parity = test_gpu_parity()
    bench = bench_gpu_16m()
    runs = run_gpu_512_audit()

    base_finals = {r["seed"]: r["final_bpb"] for r in runs["baseline_const_lr12e-3_noclip_gpu"]}
    verdicts = {}
    for cid, rlist in runs.items():
        mean_f = sum(r["final_bpb"] for r in rlist) / 3.0
        mean_b = sum(base_finals.values()) / 3.0
        trips = sum(r["overfit_guard_trips"] for r in rlist)
        beats3 = all(r["final_bpb"] < base_finals[r["seed"]] for r in rlist)
        verdicts[cid] = {
            "mean_final_locked_test_bpb": round(mean_f, 6),
            "delta_vs_baseline_bpb": round(mean_f - mean_b, 6),
            "max_regression_bpb": max(r["max_regression_bpb"] for r in rlist),
            "total_overfit_guard_trips": trips,
            "beats_baseline_all_3_seeds": beats3,
            "mean_elapsed_s": round(sum(r["elapsed_s"] for r in rlist) / 3.0, 3),
            "max_peak_vram_bytes": max(r["peak_vram_bytes"] for r in rlist),
            "promote_3seed_policy": int(trips == 0 and beats3),
        }

    out = {
        "schema": "rattle-1p4m-gpu-512step-audit-v1",
        "gpu": gpu_name,
        "compute_capability": f"sm_{cc[0]}{cc[1]}",
        "ptx_sha256": sha_bytes(ptx_bytes),
        "train_sha256": sha_bytes(TRAIN_PATH.read_bytes()),
        "locked_test_sha256": sha_bytes(TEST_PATH.read_bytes()),
        "horizon_steps": 512,
        "tokens_per_run": 512 * BATCH_SIZE * SEQ_LEN,
        "gpu_ptx_parity": parity,
        "gpu_16m_fused_clip_bench": bench,
        "runs": runs,
        "verdicts": verdicts,
    }
    print("GPU_JSON_BEGIN")
    print(json.dumps(out, indent=2))
    print("GPU_JSON_END")


if __name__ == "__main__":
    main()
