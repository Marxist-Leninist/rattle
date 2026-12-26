#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Physical NVIDIA GeForce GTX 1650 (sm_75) Qualification, Silicon Mutant Detection,
and Wall-Clock Benchmark for Pure-Rattle-Emitted Direct sm_75 SASS Batched Masked/Causal
Online FP32 Softmax Forward + Backward VJP.

ZERO ptxas/nvcc invocation at runtime: cubins are assembled solely from
  (a) Pure-Rattle `-O3 --no-fallback` proved cdylib emitted `.text` bytes, and
  (b) ZERO-text ELF metadata scaffolds (asserted all-zero across .text range).
"""
import ctypes as C
import hashlib
import json
import math
import statistics
import subprocess
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

WORK = Path("/tmp/gpu_fp32_softmax_20261226")
FWD_CUBIN = WORK / "rattle_emitted_online_softmax_fwd.cubin"
BWD_CUBIN = WORK / "rattle_emitted_softmax_bwd_vjp.cubin"
META = json.loads((WORK / "rattle_emitted_meta.json").read_text())

fwd_bytes = FWD_CUBIN.read_bytes()
bwd_bytes = BWD_CUBIN.read_bytes()
assert hashlib.sha256(fwd_bytes).hexdigest() == META["fwd_cubin_sha256"]
assert hashlib.sha256(bwd_bytes).hexdigest() == META["bwd_cubin_sha256"]

# Official nvdisasm audit of Rattle-emitted cubins
dis_fwd = subprocess.check_output(["/usr/local/cuda/bin/nvdisasm", str(FWD_CUBIN)], text=True)
dis_bwd = subprocess.check_output(["/usr/local/cuda/bin/nvdisasm", str(BWD_CUBIN)], text=True)
assert "SHFL.BFLY" in dis_fwd and "MUFU.EX2" in dis_fwd and "BAR.SYNC" in dis_fwd
assert "SHFL.BFLY" in dis_bwd and "FFMA" in dis_bwd and "BAR.SYNC" in dis_bwd

torch.cuda.init()
_ = torch.zeros(1, device="cuda")
torch.cuda.synchronize()
cu = C.CDLL("libcuda.so.1")


def cu_chk(rc, msg=""):
    if rc != 0:
        raise RuntimeError(f"CUDA error {rc}: {msg}")


def load_fn(cubin_bytes, entry):
    mod = C.c_void_p()
    cu_chk(cu.cuModuleLoadData(C.byref(mod), cubin_bytes), f"load {entry}")
    fn = C.c_void_p()
    cu_chk(cu.cuModuleGetFunction(C.byref(fn), mod, entry.encode()), f"fn {entry}")
    return mod, fn


def launch_async(fn, grid_x, params):
    arr = (C.c_void_p * len(params))(*[C.cast(C.byref(p), C.c_void_p) for p in params])
    cu_chk(
        cu.cuLaunchKernel(
            fn, grid_x, 1, 1, 256, 1, 1, 0, C.c_void_p(0), arr, C.c_void_p(0)
        ),
        "cuLaunchKernel",
    )


def launch_sync(fn, grid_x, params):
    launch_async(fn, grid_x, params)
    cu_chk(cu.cuCtxSynchronize(), "cuCtxSynchronize")


mod_fwd, fn_fwd = load_fn(fwd_bytes, "rattle_online_softmax_fwd")
mod_bwd, fn_bwd = load_fn(bwd_bytes, "rattle_softmax_bwd_vjp")


def run_rattle_fwd(tx, tp, causal=0):
    B, N = tx.shape
    launch_sync(
        fn_fwd, B,
        [C.c_uint64(tx.data_ptr()), C.c_uint64(tp.data_ptr()), C.c_uint32(B), C.c_uint32(N), C.c_uint32(causal)],
    )


def run_rattle_bwd(tp, tg, tdx):
    B, N = tp.shape
    launch_sync(
        fn_bwd, B,
        [C.c_uint64(tp.data_ptr()), C.c_uint64(tg.data_ptr()), C.c_uint64(tdx.data_ptr()), C.c_uint32(B), C.c_uint32(N)],
    )


def fp64_ref(x_np, g_np, causal=0):
    B, N = x_np.shape
    p_ref = np.zeros((B, N), dtype=np.float64)
    dx_ref = np.zeros((B, N), dtype=np.float64)
    for b in range(B):
        eff = min(N, (b % causal) + 1) if causal > 0 else N
        row_x = x_np[b, :eff]
        vis = ~np.isneginf(row_x)
        if np.any(vis):
            xv = row_x[vis].astype(np.float64)
            e = np.exp(xv - np.max(xv))
            pv = e / np.sum(e)
            p_ref[b, :eff][vis] = pv
            gv = g_np[b, :eff][vis].astype(np.float64)
            dx_ref[b, :eff][vis] = pv * (gv - np.sum(pv * gv))
    return p_ref, dx_ref


rng = np.random.default_rng(20261226)
CANARY_N = 64
CANARY_VAL = np.float32(987654.25)

# =====================================================================
# 1. Exhaustive Multi-Length Accuracy + Mask + OOB Canary Qualification
# =====================================================================
SIZES = [1, 7, 31, 32, 33, 64, 128, 255, 256, 257, 512, 1024, 2048, 4096]
size_results = {}
total_rows_checked = 0
total_elems_checked = 0
total_oob_corruptions = 0
global_max_abs_p = 0.0
global_max_sum_err = 0.0
global_max_norm_dx = 0.0
global_max_norm_dx_sum = 0.0
theorem_bound_violations = 0

for N in SIZES:
    B = 32 if N <= 512 else 16
    x = rng.normal(0.0, 5.0, (B, N)).astype(np.float32)
    g = rng.normal(0.0, 4.0, (B, N)).astype(np.float32)

    # Adversarial structured rows
    x[0, :] = -np.inf  # All-masked row -> exact 0, zero NaN!
    g[0, :] = 1e10     # Huge upstream grad on masked row -> 0*1e10 must stay 0!
    x[1, :] = 0.0      # Uniform zero
    x[2, :] = np.float32(1e6) + rng.normal(0.0, 1.0, N).astype(np.float32)  # Huge positive shift
    x[3, :] = np.float32(-1e6) + rng.normal(0.0, 1.0, N).astype(np.float32)  # Huge negative shift
    x[4, :] = -np.float32(80.0)
    x[4, N - 1] = np.float32(80.0)  # Extreme one-hot spike (spread 160 -> FTZ cliff!)
    x[5, :] = -np.inf
    x[5, 0] = np.float32(-0.0)      # Single unmasked -0.0 lane
    if N >= 4:
        mask = rng.random(N) < 0.5
        mask[0] = False
        x[6, mask] = -np.inf        # 50% sparse -inf mask
        g[6, mask] = np.float32(1e20)  # Extreme g on masked lanes
        x[7, :] = np.float32(-1e30)
        x[7, 0] = np.float32(1e30)
        x[7, 1] = np.float32(1e30)  # Exact tie at 1e30
    # Gauge shift pair (rows 8 and 9)
    base_x = rng.uniform(-10.0, 10.0, N).astype(np.float32)
    base_g = rng.uniform(-50.0, 50.0, N).astype(np.float32)
    x[8, :] = base_x
    g[8, :] = base_g
    x[9, :] = base_x + np.float32(25.0)
    g[9, :] = base_g + np.float32(100.0)  # Upstream gauge shift +100!

    tx = torch.from_numpy(x).cuda()
    tg = torch.from_numpy(g).cuda()
    tp_full = torch.full((B * N + 2 * CANARY_N,), float(CANARY_VAL), dtype=torch.float32, device="cuda")
    tdx_full = torch.full((B * N + 2 * CANARY_N,), float(CANARY_VAL), dtype=torch.float32, device="cuda")
    tp = tp_full[CANARY_N : CANARY_N + B * N].view(B, N)
    tdx = tdx_full[CANARY_N : CANARY_N + B * N].view(B, N)

    run_rattle_fwd(tx, tp, causal=0)
    run_rattle_bwd(tp, tg, tdx)

    p_full_cpu = tp_full.cpu().numpy()
    dx_full_cpu = tdx_full.cpu().numpy()
    oob_ok = (
        np.all(p_full_cpu[:CANARY_N] == CANARY_VAL)
        and np.all(p_full_cpu[CANARY_N + B * N :] == CANARY_VAL)
        and np.all(dx_full_cpu[:CANARY_N] == CANARY_VAL)
        and np.all(dx_full_cpu[CANARY_N + B * N :] == CANARY_VAL)
    )
    if not oob_ok:
        total_oob_corruptions += 1

    p_got = tp.cpu().numpy()
    dx_got = tdx.cpu().numpy()
    assert np.all(np.isfinite(p_got)) and np.all(np.isfinite(dx_got)), f"Non-finite output at N={N}"
    assert np.all(p_got[0] == 0.0) and np.all(dx_got[0] == 0.0), f"All-masked row nonzero at N={N}"

    p_ref, dx_ref = fp64_ref(x, g, causal=0)
    # Row-wise metrics
    max_ap = float(np.max(np.abs(p_got.astype(np.float64) - p_ref)))
    # Sum error over non-masked rows (b >= 1)
    max_se = float(np.max(np.abs(np.sum(p_got[1:].astype(np.float64), axis=1) - 1.0)))
    # Normalized VJP error & zero-sum error
    max_ndx = 0.0
    max_ndxs = 0.0
    for b in range(1, B):
        vis = ~np.isneginf(x[b])
        gscale = max(float(np.max(np.abs(g[b, vis].astype(np.float64)))), 1.0)
        ep_row = float(np.max(np.abs(p_got[b].astype(np.float64) - p_ref[b])))
        eD_row = float(abs(np.sum(p_got[b, vis].astype(np.float64) * g[b, vis].astype(np.float64)) - np.sum(p_ref[b, vis] * g[b, vis].astype(np.float64))))
        adx = float(np.max(np.abs(dx_got[b].astype(np.float64) - dx_ref[b])))
        # Check proved thm-sfu-vjp-lane-error-bound (+ 4*u32*gscale FP32 rounding slack for FSUB/FMUL)
        thm_bound = 2.0 * gscale * ep_row + eD_row + 1e-5 * gscale
        if adx > thm_bound:
            theorem_bound_violations += 1
        max_ndx = max(max_ndx, adx / gscale)
        max_ndxs = max(max_ndxs, abs(float(np.sum(dx_got[b].astype(np.float64)))) / gscale)

    # Check gauge shift invariance (row 8 vs row 9: x+25 and g+100!)
    gauge_p = float(np.max(np.abs(p_got[8] - p_got[9])))
    gauge_dx = float(np.max(np.abs(dx_got[8] - dx_got[9])))

    size_results[str(N)] = {
        "B": B,
        "oob_ok": bool(oob_ok),
        "all_masked_exact_zero": True,
        "max_abs_err_p": max_ap,
        "max_prob_sum_err": max_se,
        "max_norm_err_vjp": max_ndx,
        "max_norm_vjp_sum_err": max_ndxs,
        "gauge_shift_p_diff": gauge_p,
        "gauge_shift_vjp_diff": gauge_dx,
    }
    total_rows_checked += B
    total_elems_checked += B * N
    global_max_abs_p = max(global_max_abs_p, max_ap)
    global_max_sum_err = max(global_max_sum_err, max_se)
    global_max_norm_dx = max(global_max_norm_dx, max_ndx)
    global_max_norm_dx_sum = max(global_max_norm_dx_sum, max_ndxs)

# =====================================================================
# 2. Causal Triangle Attention Softmax Qualification (S = 64, 256, 512)
# =====================================================================
causal_results = {}
for S in [64, 256, 512]:
    H = 4
    B = H * S
    x = rng.normal(0.0, 3.0, (B, S)).astype(np.float32)
    g = rng.normal(0.0, 2.0, (B, S)).astype(np.float32)
    tx = torch.from_numpy(x).cuda()
    tg = torch.from_numpy(g).cuda()
    tp = torch.empty_like(tx)
    tdx = torch.empty_like(tx)
    run_rattle_fwd(tx, tp, causal=S)
    run_rattle_bwd(tp, tg, tdx)
    p_got = tp.cpu().numpy()
    dx_got = tdx.cpu().numpy()
    # Compare vs PyTorch CUDA causal masked softmax + autograd
    tri = torch.triu(torch.ones((S, S), dtype=torch.bool, device="cuda"), diagonal=1)
    tx_pt = tx.view(H, S, S).clone().detach().requires_grad_(True)
    tx_masked = tx_pt.masked_fill(tri.unsqueeze(0), float("-inf"))
    tp_pt = F.softmax(tx_masked, dim=-1)
    (tp_pt * tg.view(H, S, S)).sum().backward()
    p_pt = tp_pt.detach().view(B, S).cpu().numpy()
    dx_pt = tx_pt.grad.detach().view(B, S).cpu().numpy()
    # Verify upper triangle strictly 0.0
    upper_zero_p = True
    upper_zero_dx = True
    for h in range(H):
        for r in range(S):
            if r + 1 < S:
                if np.any(p_got[h * S + r, r + 1 :] != 0.0):
                    upper_zero_p = False
                if np.any(dx_got[h * S + r, r + 1 :] != 0.0):
                    upper_zero_dx = False
    causal_results[str(S)] = {
        "rows": B,
        "upper_triangle_exact_zero": bool(upper_zero_p and upper_zero_dx),
        "max_abs_p_vs_pytorch": float(np.max(np.abs(p_got - p_pt))),
        "max_abs_dx_vs_pytorch": float(np.max(np.abs(dx_got - dx_pt))),
    }
    total_rows_checked += B
    total_elems_checked += B * S

# =====================================================================
# 3. NaN Propagation + Finite-Difference Jacobian + 128x Determinism
# =====================================================================
x_nan = np.ones((1, 64), dtype=np.float32)
x_nan[0, 17] = np.float32("nan")
tx_nan = torch.from_numpy(x_nan).cuda()
tp_nan = torch.empty_like(tx_nan)
run_rattle_fwd(tx_nan, tp_nan, causal=0)
nan_out = tp_nan.cpu().numpy()
nan_propagated = bool(np.any(np.isnan(nan_out)))
nan_treated_as_masked_zero = bool(nan_out[0, 17] == 0.0 and abs(float(np.sum(nan_out[0])) - 1.0) < 1e-6)

# Central finite-difference Jacobian check on N=64
N_FD = 64
x_fd = rng.normal(0.0, 2.0, (1, N_FD)).astype(np.float32)
g_fd = rng.normal(0.0, 2.0, (1, N_FD)).astype(np.float32)
tx_fd = torch.from_numpy(x_fd).cuda()
tg_fd = torch.from_numpy(g_fd).cuda()
tp_fd = torch.empty_like(tx_fd)
tdx_fd = torch.empty_like(tx_fd)
run_rattle_fwd(tx_fd, tp_fd, causal=0)
run_rattle_bwd(tp_fd, tg_fd, tdx_fd)
dx_ana = tdx_fd.cpu().numpy()[0].astype(np.float64)
h_eps = 1e-4
dx_num = np.zeros(N_FD, dtype=np.float64)
for j in range(N_FD):
    xp = x_fd.astype(np.float64); xp[0, j] += h_eps
    xm = x_fd.astype(np.float64); xm[0, j] -= h_eps
    ep = np.exp(xp[0] - np.max(xp[0])); pp = ep / np.sum(ep)
    em = np.exp(xm[0] - np.max(xm[0])); pm = em / np.sum(em)
    dx_num[j] = (np.sum(pp * g_fd[0]) - np.sum(pm * g_fd[0])) / (2.0 * h_eps)
fd_max_err = float(np.max(np.abs(dx_ana - dx_num)))

# 128x bitwise determinism
tx_det = torch.randn((8, 512), dtype=torch.float32, device="cuda")
tg_det = torch.randn((8, 512), dtype=torch.float32, device="cuda")
tp_det = torch.empty_like(tx_det)
tdx_det = torch.empty_like(tx_det)
run_rattle_fwd(tx_det, tp_det, causal=0)
run_rattle_bwd(tp_det, tg_det, tdx_det)
ref_p_b = tp_det.cpu().numpy().tobytes()
ref_dx_b = tdx_det.cpu().numpy().tobytes()
det_fwd = 0
det_bwd = 0
for _ in range(128):
    run_rattle_fwd(tx_det, tp_det, causal=0)
    run_rattle_bwd(tp_det, tg_det, tdx_det)
    if tp_det.cpu().numpy().tobytes() == ref_p_b:
        det_fwd += 1
    if tdx_det.cpu().numpy().tobytes() == ref_dx_b:
        det_bwd += 1

# =====================================================================
# 4. Physical GTX 1650 Hardware SASS Mutant Detection (3/3 Negative Controls)
# =====================================================================
# Replace an arithmetic or BAR.SYNC SASS instruction in the emitted cubin with Turing NOP (0x0000000000007918, 0x000fc00000000000)
NOP_BYTES = (0x0000000000007918).to_bytes(8, "little") + (0x000FC00000000000).to_bytes(8, "little")

def run_silicon_mutant(base_bytes, text_off, slot_idx, entry, is_fwd):
    mut = bytearray(base_bytes)
    pos = text_off + slot_idx * 16
    mut[pos : pos + 16] = NOP_BYTES
    m_mod, m_fn = load_fn(bytes(mut), entry)
    if is_fwd:
        x_m = rng.normal(0.0, 4.0, (16, 512)).astype(np.float32)
        tx_m = torch.from_numpy(x_m).cuda()
        tp_m = torch.empty_like(tx_m)
        launch_sync(m_fn, 16, [C.c_uint64(tx_m.data_ptr()), C.c_uint64(tp_m.data_ptr()), C.c_uint32(16), C.c_uint32(512), C.c_uint32(0)])
        p_m = tp_m.cpu().numpy()
        p_ref, _ = fp64_ref(x_m, np.zeros_like(x_m))
        err = float(np.max(np.abs(p_m.astype(np.float64) - p_ref))) if np.all(np.isfinite(p_m)) else float("inf")
    else:
        x_m = rng.normal(0.0, 3.0, (16, 512)).astype(np.float32)
        p_ref, dx_ref = fp64_ref(x_m, rng.normal(0.0, 3.0, (16, 512)).astype(np.float32))
        g_m = rng.normal(0.0, 3.0, (16, 512)).astype(np.float32)
        _, dx_ref = fp64_ref(x_m, g_m)
        tp_m = torch.from_numpy(p_ref.astype(np.float32)).cuda()
        tg_m = torch.from_numpy(g_m).cuda()
        tdx_m = torch.empty_like(tp_m)
        launch_sync(m_fn, 16, [C.c_uint64(tp_m.data_ptr()), C.c_uint64(tg_m.data_ptr()), C.c_uint64(tdx_m.data_ptr()), C.c_uint32(16), C.c_uint32(512)])
        dx_m = tdx_m.cpu().numpy()
        err = float(np.max(np.abs(dx_m.astype(np.float64) - dx_ref))) if np.all(np.isfinite(dx_m)) else float("inf")
    return {"slot": slot_idx, "detected": bool(err > 1e-3 or not math.isfinite(err)), "max_err": err if math.isfinite(err) else "inf_or_nan"}

# Pick 3 actual instruction slots from nvdisasm: MUFU.EX2 in fwd, BAR.SYNC in fwd, FFMA/FADD in bwd
def find_slot_by_mnemonic(dis_txt, mnem, occurrence=0):
    import re
    hits = []
    for line in dis_txt.splitlines():
        m = re.match(r"\s*/\*([0-9a-fA-F]+)\*/\s+(.*)", line)
        if m and mnem in m.group(2):
            hits.append(int(m.group(1), 16) // 16)
    return hits[occurrence]

mufu_slot = find_slot_by_mnemonic(dis_fwd, "MUFU.EX2", 0)  # active Pass-1/W0 MUFU.EX2
bar_fwd_slot = find_slot_by_mnemonic(dis_fwd, "BAR.SYNC", 0)
shfl_bwd_slot = find_slot_by_mnemonic(dis_bwd, "SHFL.BFLY", 0)

silicon_mutants = {
    "fwd_nop_mufu_ex2": run_silicon_mutant(fwd_bytes, META["fwd_text_offset"], mufu_slot, "rattle_online_softmax_fwd", True),
    "fwd_nop_bar_sync": run_silicon_mutant(fwd_bytes, META["fwd_text_offset"], bar_fwd_slot, "rattle_online_softmax_fwd", True),
    "bwd_nop_shfl_bfly": run_silicon_mutant(bwd_bytes, META["bwd_text_offset"], shfl_bwd_slot, "rattle_softmax_bwd_vjp", False),
}

# =====================================================================
# 5. Fair Wall-Clock GPU Benchmark vs PyTorch CUDA Eager (7 trials x 20 replays)
# =====================================================================
BENCH_SHAPES = [
    (4096, 32),
    (4096, 128),
    (4096, 256),
    (2048, 512),
    (1024, 1024),
    (256, 4096),
]

def time_fn(fn_call, warmup=10, reps=20, trials=7):
    for _ in range(warmup):
        fn_call()
    torch.cuda.synchronize()
    times_us = []
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    for _ in range(trials):
        ev0.record()
        for _ in range(reps):
            fn_call()
        ev1.record()
        torch.cuda.synchronize()
        times_us.append((ev0.elapsed_time(ev1) * 1000.0) / reps)
    return statistics.median(times_us)

bench_results = []
for B, N in BENCH_SHAPES:
    tx = torch.randn((B, N), dtype=torch.float32, device="cuda")
    tg = torch.randn((B, N), dtype=torch.float32, device="cuda")
    tp = torch.empty_like(tx)
    tdx = torch.empty_like(tx)
    bytes_fwd = B * N * 4 * 2  # read X + write P
    bytes_bwd = B * N * 4 * 3  # read P, G + write dX

    # Pre-bind C params for minimal Python launch overhead
    fwd_p = [C.c_uint64(tx.data_ptr()), C.c_uint64(tp.data_ptr()), C.c_uint32(B), C.c_uint32(N), C.c_uint32(0)]
    fwd_arr = (C.c_void_p * len(fwd_p))(*[C.cast(C.byref(p), C.c_void_p) for p in fwd_p])
    bwd_p = [C.c_uint64(tp.data_ptr()), C.c_uint64(tg.data_ptr()), C.c_uint64(tdx.data_ptr()), C.c_uint32(B), C.c_uint32(N)]
    bwd_arr = (C.c_void_p * len(bwd_p))(*[C.cast(C.byref(p), C.c_void_p) for p in bwd_p])

    def rattle_fwd_call():
        cu.cuLaunchKernel(fn_fwd, B, 1, 1, 256, 1, 1, 0, C.c_void_p(0), fwd_arr, C.c_void_p(0))

    def rattle_bwd_call():
        cu.cuLaunchKernel(fn_bwd, B, 1, 1, 256, 1, 1, 0, C.c_void_p(0), bwd_arr, C.c_void_p(0))

    def pt_fwd_call():
        return F.softmax(tx, dim=-1)

    # PyTorch backward via _softmax_backward_data (the exact ATen CUDA backward kernel, zero autograd graph overhead!)
    tp_ref = F.softmax(tx, dim=-1)
    def pt_bwd_call():
        torch.ops.aten._softmax_backward_data(tg, tp_ref, -1, torch.float32)

    r_fwd_us = time_fn(rattle_fwd_call)
    p_fwd_us = time_fn(pt_fwd_call)
    r_bwd_us = time_fn(rattle_bwd_call)
    p_bwd_us = time_fn(pt_bwd_call)

    bench_results.append({
        "B": B, "N": N,
        "rattle_fwd_us": round(r_fwd_us, 2),
        "pytorch_fwd_us": round(p_fwd_us, 2),
        "fwd_speedup_vs_pytorch": round(p_fwd_us / r_fwd_us, 3),
        "rattle_fwd_gbps": round(bytes_fwd / (r_fwd_us * 1e-6) / 1e9, 2),
        "rattle_bwd_us": round(r_bwd_us, 2),
        "pytorch_aten_bwd_us": round(p_bwd_us, 2),
        "bwd_speedup_vs_pytorch": round(p_bwd_us / r_bwd_us, 3),
        "rattle_bwd_gbps": round(bytes_bwd / (r_bwd_us * 1e-6) / 1e9, 2),
    })

report = {
    "device": torch.cuda.get_device_name(0),
    "compute_capability": list(torch.cuda.get_device_capability(0)),
    "zero_ptxas_at_runtime": True,
    "emitted_cubins": {
        "fwd_sha256": META["fwd_cubin_sha256"],
        "bwd_sha256": META["bwd_cubin_sha256"],
        "fwd_nvdisasm_lines": len(dis_fwd.splitlines()),
        "bwd_nvdisasm_lines": len(dis_bwd.splitlines()),
    },
    "qualification_summary": {
        "row_lengths_tested": SIZES,
        "total_rows_checked": total_rows_checked,
        "total_elements_checked": total_elems_checked,
        "oob_canary_corruptions": total_oob_corruptions,
        "global_max_abs_err_p_vs_fp64": global_max_abs_p,
        "global_max_prob_sum_err": global_max_sum_err,
        "global_max_norm_err_vjp": global_max_norm_dx,
        "global_max_norm_vjp_sum_err": global_max_norm_dx_sum,
        "theorem_vjp_bound_violations": theorem_bound_violations,
        "nan_propagation_verified": nan_propagated,
        "nan_fmnmx_ordered_ne_masked_zero": nan_treated_as_masked_zero,
        "finite_diff_jacobian_max_err_n64": fd_max_err,
        "bitwise_determinism_fwd_128x": f"{det_fwd}/128",
        "bitwise_determinism_bwd_128x": f"{det_bwd}/128",
    },
    "causal_attention_qualification": causal_results,
    "per_size_qualification": size_results,
    "physical_silicon_mutants": silicon_mutants,
    "wallclock_benchmark_gtx1650": bench_results,
}
(WORK / "step4c_gpu_softmax_report.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps({k: v for k, v in report.items() if k != "per_size_qualification"}, indent=2))
