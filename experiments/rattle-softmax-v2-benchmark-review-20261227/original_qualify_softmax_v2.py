#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Physical NVIDIA GeForce GTX 1650 (sm_75) Qualification, 6-Regime Silicon Mutant
Detection, and Dual-Mode (Eager + CUDA-Graph Zero-Overhead) Wall-Clock Benchmark
for Pure-Rattle-Emitted Direct sm_75 SASS Multi-Regime FP32 Softmax v2 (12 Kernels).

ZERO ptxas/nvcc at runtime: all 12 cubins are assembled purely from
  (a) Pure-Rattle `-O3 --no-fallback` proved cdylib emitted `.text` bytes, and
  (b) ZERO-text ELF metadata scaffolds (asserted all-zero across .text range).
"""
import ctypes as C
import hashlib
import json
import math
import re
import statistics
import subprocess
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

WORK = Path("/tmp/gpu_fp32_softmax_v2_run")
META = json.loads((WORK / "rattle_emitted_v2_meta.json").read_text())

torch.cuda.init()
_ = torch.zeros(1, device="cuda")
torch.cuda.synchronize()
cu = C.CDLL("libcuda.so.1")


def cu_chk(rc, msg=""):
    if rc != 0:
        raise RuntimeError(f"CUDA error {rc}: {msg}")


def load_fn(cubin_bytes: bytes, entry: str):
    mod = C.c_void_p()
    cu_chk(cu.cuModuleLoadData(C.byref(mod), cubin_bytes), f"load {entry}")
    fn = C.c_void_p()
    cu_chk(cu.cuModuleGetFunction(C.byref(fn), mod, entry.encode()), f"fn {entry}")
    return mod, fn


# Verify all 12 cubins against Rattle emitted metadata + official nvdisasm audit
kernels_by_id = {}
disasm_by_id = {}
nvdisasm_audit = []
for km in META["kernels"]:
    kid = km["id"]
    cpath = WORK / "cubins" / km["cubin_file"]
    cbytes = cpath.read_bytes()
    assert hashlib.sha256(cbytes).hexdigest() == km["cubin_sha256"], f"SHA mismatch kid={kid}"
    dis = subprocess.check_output(["/usr/local/cuda/bin/nvdisasm", str(cpath)], text=True)
    assert "SHFL.BFLY" in dis, f"Missing SHFL.BFLY in {km['name']}"
    if km["direction"] == "fwd":
        assert "MUFU.EX2" in dis and "MUFU.RCP" in dis, f"Missing SFU in {km['name']}"
    if km["regime"] <= 3:
        assert "BAR.SYNC" not in dis, f"Unexpected BAR.SYNC in warp regime {km['name']}"
        assert "LDG.E.128" in dis and "STG.E.128" in dis, f"Missing float4 in {km['name']}"
    elif km["regime"] == 4:
        assert "BAR.SYNC" in dis and "LDG.E.128" in dis and "STG.E.128" in dis
    else:
        assert "BAR.SYNC" in dis
    mod, fn = load_fn(cbytes, km["entry"])
    kernels_by_id[kid] = (mod, fn, km, cbytes)
    disasm_by_id[kid] = dis
    nvdisasm_audit.append({
        "id": kid, "name": km["name"], "regime": km["regime"], "direction": km["direction"],
        "n_slots": km["n_slots"], "text_bytes": km["text_bytes"],
        "cubin_sha256": km["cubin_sha256"], "bar_sync_slots": km["bar_sync_slots"],
        "nvdisasm_lines": len(dis.splitlines()),
        "has_ldg128": "LDG.E.128" in dis, "has_stg128": "STG.E.128" in dis,
        "has_mufu_ex2": "MUFU.EX2" in dis, "has_mufu_rcp": "MUFU.RCP" in dis,
    })


# Exact mirror of formally-proved Rattle dispatch functions:
#   rattle_sm75_dispatch_regime(N, aligned16) & rattle_sm75_dispatch_grid(B, regime)
def dispatch_regime(N: int, aligned16: int) -> int:
    if aligned16 == 0 or (N % 4) != 0:
        return 5
    if N <= 32:
        return 0
    if N <= 128:
        return 1
    if N <= 256:
        return 2
    if N <= 512:
        return 3
    if N <= 4096:
        return 4
    return 5


def dispatch_grid(B: int, regime: int) -> int:
    if regime == 0:
        return (B + 15) // 16
    if regime == 1:
        return (B + 7) // 8
    if regime in (2, 3):
        return (B + 3) // 4
    return B


def launch_sync(fn, grid_x: int, block_x: int, params):
    arr = (C.c_void_p * len(params))(*[C.cast(C.byref(p), C.c_void_p) for p in params])
    cu_chk(
        cu.cuLaunchKernel(fn, grid_x, 1, 1, block_x, 1, 1, 0, C.c_void_p(0), arr, C.c_void_p(0)),
        "cuLaunchKernel",
    )
    cu_chk(cu.cuCtxSynchronize(), "cuCtxSynchronize")


def run_rattle_fwd(tx: torch.Tensor, tp: torch.Tensor, causal: int = 0) -> int:
    B, N = tx.shape
    al16 = 1 if (tx.data_ptr() % 16 == 0 and tp.data_ptr() % 16 == 0) else 0
    reg = dispatch_regime(N, al16)
    _, fn, km, _ = kernels_by_id[reg]
    gx = dispatch_grid(B, reg)
    launch_sync(
        fn, gx, km["block_x"],
        [C.c_uint64(tx.data_ptr()), C.c_uint64(tp.data_ptr()), C.c_uint32(B), C.c_uint32(N), C.c_uint32(causal)],
    )
    return reg


def run_rattle_bwd(tp: torch.Tensor, tg: torch.Tensor, tdx: torch.Tensor) -> int:
    B, N = tp.shape
    al16 = 1 if (tp.data_ptr() % 16 == 0 and tg.data_ptr() % 16 == 0 and tdx.data_ptr() % 16 == 0) else 0
    reg = dispatch_regime(N, al16)
    _, fn, km, _ = kernels_by_id[reg + 6]
    gx = dispatch_grid(B, reg)
    launch_sync(
        fn, gx, km["block_x"],
        [C.c_uint64(tp.data_ptr()), C.c_uint64(tg.data_ptr()), C.c_uint64(tdx.data_ptr()), C.c_uint32(B), C.c_uint32(N)],
    )
    return reg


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


rng = np.random.default_rng(20261227)
CANARY_N = 64  # multiple of 4 floats = 256 bytes -> keeps 16B alignment!
CANARY_VAL = np.float32(987654.25)

# =====================================================================
# 1. Exhaustive 19-Length Multi-Regime Accuracy + Odd-B + Unaligned + OOB Canary
# =====================================================================
SIZES = [1, 4, 7, 8, 16, 28, 31, 32, 33, 64, 128, 255, 256, 257, 512, 1024, 2048, 4096, 8192]
size_results = {}
regimes_exercised = set()
total_rows_checked = 0
total_elems_checked = 0
total_oob_corruptions = 0
global_max_abs_p = 0.0
global_max_sum_err = 0.0
global_max_norm_dx = 0.0
global_max_norm_dx_sum = 0.0
theorem_bound_violations = 0

for N in SIZES:
    # Deliberately use non-multiple-of-16 odd B (33 or 17) to stress partial trailing warps/sub-warps!
    B = 33 if N <= 512 else (17 if N <= 4096 else 11)
    x = rng.normal(0.0, 5.0, (B, N)).astype(np.float32)
    g = rng.normal(0.0, 4.0, (B, N)).astype(np.float32)

    x[0, :] = -np.inf; g[0, :] = 1e10
    x[1, :] = 0.0
    x[2, :] = np.float32(1e6) + rng.normal(0.0, 1.0, N).astype(np.float32)
    x[3, :] = np.float32(-1e6) + rng.normal(0.0, 1.0, N).astype(np.float32)
    x[4, :] = -np.float32(80.0); x[4, N - 1] = np.float32(80.0)
    x[5, :] = -np.inf; x[5, 0] = np.float32(-0.0)
    if N >= 4:
        mask = rng.random(N) < 0.5; mask[0] = False
        x[6, mask] = -np.inf; g[6, mask] = np.float32(1e20)
        x[7, :] = np.float32(-1e30); x[7, 0] = np.float32(1e30); x[7, 1] = np.float32(1e30)
    base_x = rng.uniform(-10.0, 10.0, N).astype(np.float32)
    base_g = rng.uniform(-50.0, 50.0, N).astype(np.float32)
    x[8, :] = base_x; g[8, :] = base_g
    x[9, :] = base_x + np.float32(25.0); g[9, :] = base_g + np.float32(100.0)

    tx = torch.from_numpy(x).cuda()
    tg = torch.from_numpy(g).cuda()
    tp_full = torch.full((B * N + 2 * CANARY_N,), float(CANARY_VAL), dtype=torch.float32, device="cuda")
    tdx_full = torch.full((B * N + 2 * CANARY_N,), float(CANARY_VAL), dtype=torch.float32, device="cuda")
    tp = tp_full[CANARY_N : CANARY_N + B * N].view(B, N)
    tdx = tdx_full[CANARY_N : CANARY_N + B * N].view(B, N)

    reg_f = run_rattle_fwd(tx, tp, causal=0)
    reg_b = run_rattle_bwd(tp, tg, tdx)
    assert reg_f == reg_b
    regimes_exercised.add(reg_f)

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
    max_ap = float(np.max(np.abs(p_got.astype(np.float64) - p_ref)))
    max_se = float(np.max(np.abs(np.sum(p_got[1:].astype(np.float64), axis=1) - 1.0)))
    max_ndx = 0.0
    max_ndxs = 0.0
    for b in range(1, B):
        vis = ~np.isneginf(x[b])
        gscale = max(float(np.max(np.abs(g[b, vis].astype(np.float64)))), 1.0)
        ep_row = float(np.max(np.abs(p_got[b].astype(np.float64) - p_ref[b])))
        eD_row = float(abs(np.sum(p_got[b, vis].astype(np.float64) * g[b, vis].astype(np.float64)) - np.sum(p_ref[b, vis] * g[b, vis].astype(np.float64))))
        adx = float(np.max(np.abs(dx_got[b].astype(np.float64) - dx_ref[b])))
        if adx > 2.0 * gscale * ep_row + eD_row + 1e-5 * gscale:
            theorem_bound_violations += 1
        max_ndx = max(max_ndx, adx / gscale)
        max_ndxs = max(max_ndxs, abs(float(np.sum(dx_got[b].astype(np.float64)))) / gscale)

    size_results[str(N)] = {
        "B": B, "regime": reg_f, "oob_ok": bool(oob_ok),
        "all_masked_exact_zero": True,
        "max_abs_err_p": max_ap, "max_prob_sum_err": max_se,
        "max_norm_err_vjp": max_ndx, "max_norm_vjp_sum_err": max_ndxs,
        "gauge_shift_p_diff": float(np.max(np.abs(p_got[8] - p_got[9]))),
        "gauge_shift_vjp_diff": float(np.max(np.abs(dx_got[8] - dx_got[9]))),
    }
    total_rows_checked += B
    total_elems_checked += B * N
    global_max_abs_p = max(global_max_abs_p, max_ap)
    global_max_sum_err = max(global_max_sum_err, max_se)
    global_max_norm_dx = max(global_max_norm_dx, max_ndx)
    global_max_norm_dx_sum = max(global_max_norm_dx_sum, max_ndxs)

assert regimes_exercised == {0, 1, 2, 3, 4, 5}, f"Not all 6 regimes exercised: {regimes_exercised}"

# Explicit unaligned 4-byte-offset pointer safety test (must route cleanly to Regime 5!)
buf_ua = torch.randn((16 * 128 + 3,), dtype=torch.float32, device="cuda")
tx_ua = buf_ua[1 : 1 + 16 * 128].view(16, 128)
assert tx_ua.data_ptr() % 16 == 4
tp_ua = torch.empty_like(tx_ua)
reg_ua = run_rattle_fwd(tx_ua, tp_ua, causal=0)
assert reg_ua == 5, f"Unaligned view routed to {reg_ua} instead of 5!"
unaligned_err = float((tp_ua - F.softmax(tx_ua, dim=-1)).abs().max().item())
assert unaligned_err < 1e-6

# =====================================================================
# 2. Causal Triangle Attention Qualification across Regimes 0..4 (S=32..1024)
# =====================================================================
causal_results = {}
for S in [32, 64, 128, 256, 512, 1024]:
    H = 4 if S <= 512 else 2
    B = H * S
    x = rng.normal(0.0, 3.0, (B, S)).astype(np.float32)
    g = rng.normal(0.0, 2.0, (B, S)).astype(np.float32)
    tx = torch.from_numpy(x).cuda(); tg = torch.from_numpy(g).cuda()
    tp = torch.empty_like(tx); tdx = torch.empty_like(tx)
    reg_c = run_rattle_fwd(tx, tp, causal=S)
    run_rattle_bwd(tp, tg, tdx)
    p_got = tp.cpu().numpy(); dx_got = tdx.cpu().numpy()
    tri = torch.triu(torch.ones((S, S), dtype=torch.bool, device="cuda"), diagonal=1)
    tx_pt = tx.view(H, S, S).clone().detach().requires_grad_(True)
    tp_pt = F.softmax(tx_pt.masked_fill(tri.unsqueeze(0), float("-inf")), dim=-1)
    (tp_pt * tg.view(H, S, S)).sum().backward()
    p_pt = tp_pt.detach().view(B, S).cpu().numpy()
    dx_pt = tx_pt.grad.detach().view(B, S).cpu().numpy()
    uz = True
    for h in range(H):
        for r in range(S):
            if r + 1 < S and (np.any(p_got[h * S + r, r + 1 :] != 0.0) or np.any(dx_got[h * S + r, r + 1 :] != 0.0)):
                uz = False
    causal_results[str(S)] = {
        "rows": B, "regime": reg_c,
        "upper_triangle_exact_zero": uz,
        "max_abs_p_vs_pytorch": float(np.max(np.abs(p_got - p_pt))),
        "max_abs_dx_vs_pytorch": float(np.max(np.abs(dx_got - dx_pt))),
    }
    assert uz and causal_results[str(S)]["max_abs_p_vs_pytorch"] < 1e-6
    total_rows_checked += B
    total_elems_checked += B * S

# =====================================================================
# 3. Finite-Difference Jacobian & 128x Bitwise Determinism across ALL 6 Regimes
# =====================================================================
fd_results = {}
for N_FD in [32, 64, 256, 512]:
    x_fd = rng.normal(0.0, 2.0, (1, N_FD)).astype(np.float32)
    g_fd = rng.normal(0.0, 2.0, (1, N_FD)).astype(np.float32)
    tx_fd = torch.from_numpy(x_fd).cuda(); tg_fd = torch.from_numpy(g_fd).cuda()
    tp_fd = torch.empty_like(tx_fd); tdx_fd = torch.empty_like(tx_fd)
    reg_fd = run_rattle_fwd(tx_fd, tp_fd, causal=0)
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
    fd_results[str(N_FD)] = {"regime": reg_fd, "max_err": float(np.max(np.abs(dx_ana - dx_num)))}

det_results = {}
for reg, N_det in [(0, 32), (1, 128), (2, 256), (3, 512), (4, 1024), (5, 513)]:
    tx_d = torch.randn((17, N_det), dtype=torch.float32, device="cuda")
    tg_d = torch.randn((17, N_det), dtype=torch.float32, device="cuda")
    tp_d = torch.empty_like(tx_d); tdx_d = torch.empty_like(tx_d)
    assert run_rattle_fwd(tx_d, tp_d) == reg
    assert run_rattle_bwd(tp_d, tg_d, tdx_d) == reg
    rp = tp_d.cpu().numpy().tobytes(); rdx = tdx_d.cpu().numpy().tobytes()
    df = db = 0
    for _ in range(128):
        run_rattle_fwd(tx_d, tp_d); run_rattle_bwd(tp_d, tg_d, tdx_d)
        if tp_d.cpu().numpy().tobytes() == rp: df += 1
        if tdx_d.cpu().numpy().tobytes() == rdx: db += 1
    det_results[f"regime_{reg}_N{N_det}"] = {"fwd": f"{df}/128", "bwd": f"{db}/128"}
    assert df == 128 and db == 128

# =====================================================================
# 4. Physical GTX 1650 Hardware SASS Mutant Detection (6/6 — 1 per Regime!)
# =====================================================================
NOP_BYTES = (0x0000000000007918).to_bytes(8, "little") + (0x000FC00000000000).to_bytes(8, "little")


def find_slot(dis_txt: str, mnem: str, occ: int = 0) -> int:
    hits = []
    for line in dis_txt.splitlines():
        m = re.match(r"\s*/\*([0-9a-fA-F]+)\*/\s+(.*)", line)
        if m and mnem in m.group(2):
            hits.append(int(m.group(1), 16) // 16)
    return hits[occ]


def run_silicon_mutant(kid: int, mnem: str, N_test: int, occ: int = 0):
    _, _, km, base_bytes = kernels_by_id[kid]
    slot = find_slot(disasm_by_id[kid], mnem, occ)
    mut = bytearray(base_bytes)
    pos = km["text_offset"] + slot * 16
    mut[pos : pos + 16] = NOP_BYTES
    m_mod, m_fn = load_fn(bytes(mut), km["entry"])
    B = 16
    gx = dispatch_grid(B, km["regime"])
    x_m = rng.normal(0.0, 4.0, (B, N_test)).astype(np.float32)
    g_m = rng.normal(0.0, 3.0, (B, N_test)).astype(np.float32)
    p_ref, dx_ref = fp64_ref(x_m, g_m)
    if km["direction"] == "fwd":
        tx_m = torch.from_numpy(x_m).cuda(); tp_m = torch.empty_like(tx_m)
        launch_sync(m_fn, gx, km["block_x"], [C.c_uint64(tx_m.data_ptr()), C.c_uint64(tp_m.data_ptr()), C.c_uint32(B), C.c_uint32(N_test), C.c_uint32(0)])
        got = tp_m.cpu().numpy()
        err = float(np.max(np.abs(got.astype(np.float64) - p_ref))) if np.all(np.isfinite(got)) else float("inf")
    else:
        tp_m = torch.from_numpy(p_ref.astype(np.float32)).cuda()
        tg_m = torch.from_numpy(g_m).cuda(); tdx_m = torch.empty_like(tp_m)
        launch_sync(m_fn, gx, km["block_x"], [C.c_uint64(tp_m.data_ptr()), C.c_uint64(tg_m.data_ptr()), C.c_uint64(tdx_m.data_ptr()), C.c_uint32(B), C.c_uint32(N_test)])
        got = tdx_m.cpu().numpy()
        err = float(np.max(np.abs(got.astype(np.float64) - dx_ref))) if np.all(np.isfinite(got)) else float("inf")
    return {"kernel": km["name"], "mnemonic": mnem, "slot": slot, "detected": bool(err > 1e-3 or not math.isfinite(err)), "max_err": err if math.isfinite(err) else "inf_or_nan"}


silicon_mutants = {
    "r0_fwd_nop_mufu_ex2":  run_silicon_mutant(0,  "MUFU.EX2",  32,   -1),
    "r1_fwd_nop_mufu_rcp":  run_silicon_mutant(1,  "MUFU.RCP",  128,  -1),
    "r2_bwd_nop_shfl_bfly": run_silicon_mutant(8,  "SHFL.BFLY", 256,   0),
    "r3_fwd_nop_shfl_bfly": run_silicon_mutant(3,  "SHFL.BFLY", 512,   0),
    "r4_fwd_nop_mufu_rcp":  run_silicon_mutant(4,  "MUFU.RCP",  1024, -1),
    "r5_bwd_nop_shfl_bfly": run_silicon_mutant(11, "SHFL.BFLY", 513,   0),
}
assert all(v["detected"] for v in silicon_mutants.values()), f"Missed silicon mutant: {silicon_mutants}"

# =====================================================================
# 5. Dual-Mode Wall-Clock GPU Benchmark vs PyTorch CUDA
#    (A) Eager (matches v1 protocol), AND (B) CUDA Graph (0 Python/Alloc Overhead!)
# =====================================================================
def time_eager(fn_call, warmup=10, reps=30, trials=7):
    for _ in range(warmup):
        fn_call()
    torch.cuda.synchronize()
    ts = []
    e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
    for _ in range(trials):
        e0.record()
        for _ in range(reps):
            fn_call()
        e1.record()
        torch.cuda.synchronize()
        ts.append((e0.elapsed_time(e1) * 1000.0) / reps)
    return statistics.median(ts)


def time_graph(fn_setup, reps=50, trials=7):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(5):
            fn_setup(s.cuda_stream)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        for _ in range(reps):
            fn_setup(s.cuda_stream)
    torch.cuda.synchronize()
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    ts = []
    e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
    for _ in range(trials):
        e0.record(); g.replay(); e1.record(); torch.cuda.synchronize()
        ts.append((e0.elapsed_time(e1) * 1000.0) / reps)
    return statistics.median(ts)


# Raw hardware DRAM memcpy roofline (8.39 MB = 4.19 MB read + 4.19 MB write)
_a = torch.randn((1024, 1024), dtype=torch.float32, device="cuda")
_b = torch.empty_like(_a)
copy_eager_us = time_eager(lambda: _b.copy_(_a))
copy_graph_us = time_graph(lambda st: _b.copy_(_a))
roofline = {
    "bytes_8mb": 8 * 1024 * 1024,
    "torch_copy_eager_us": round(copy_eager_us, 2),
    "torch_copy_eager_gbps": round((8 * 1024 * 1024) / (copy_eager_us * 1e-6) / 1e9, 2),
    "torch_copy_graph_us": round(copy_graph_us, 2),
    "torch_copy_graph_gbps": round((8 * 1024 * 1024) / (copy_graph_us * 1e-6) / 1e9, 2),
}

BENCH_SHAPES = [
    (4096, 32),
    (4096, 64),
    (4096, 128),
    (4096, 256),
    (2048, 512),
    (1024, 1024),
    (512, 2048),
    (256, 4096),
    (128, 8192),  # Regime 5 streaming fallback honest disclosure
]

bench_eager = []
bench_graph = []
for B, N in BENCH_SHAPES:
    tx = torch.randn((B, N), dtype=torch.float32, device="cuda")
    tg = torch.randn((B, N), dtype=torch.float32, device="cuda")
    tp = torch.empty_like(tx); tdx = torch.empty_like(tx)
    tp_ref = F.softmax(tx, dim=-1)
    reg = dispatch_regime(N, 1)
    _, ff, fkm, _ = kernels_by_id[reg]
    _, bf, bkm, _ = kernels_by_id[reg + 6]
    gx = dispatch_grid(B, reg)
    bytes_fwd = B * N * 4 * 2
    bytes_bwd = B * N * 4 * 3

    fp = [C.c_uint64(tx.data_ptr()), C.c_uint64(tp.data_ptr()), C.c_uint32(B), C.c_uint32(N), C.c_uint32(0)]
    farr = (C.c_void_p * 5)(*[C.cast(C.byref(p), C.c_void_p) for p in fp])
    bp = [C.c_uint64(tp_ref.data_ptr()), C.c_uint64(tg.data_ptr()), C.c_uint64(tdx.data_ptr()), C.c_uint32(B), C.c_uint32(N)]
    barr = (C.c_void_p * 5)(*[C.cast(C.byref(p), C.c_void_p) for p in bp])

    # Eager timing
    rf_e = time_eager(lambda: cu.cuLaunchKernel(ff, gx, 1, 1, fkm["block_x"], 1, 1, 0, C.c_void_p(0), farr, C.c_void_p(0)))
    pf_e = time_eager(lambda: F.softmax(tx, dim=-1))
    rb_e = time_eager(lambda: cu.cuLaunchKernel(bf, gx, 1, 1, bkm["block_x"], 1, 1, 0, C.c_void_p(0), barr, C.c_void_p(0)))
    pb_e = time_eager(lambda: torch.ops.aten._softmax_backward_data(tg, tp_ref, -1, torch.float32))
    bench_eager.append({
        "B": B, "N": N, "regime": reg, "kernel_fwd": fkm["name"],
        "rattle_fwd_us": round(rf_e, 2), "pytorch_fwd_us": round(pf_e, 2),
        "fwd_speedup_vs_pytorch": round(pf_e / rf_e, 3),
        "rattle_fwd_gbps": round(bytes_fwd / (rf_e * 1e-6) / 1e9, 2),
        "rattle_bwd_us": round(rb_e, 2), "pytorch_aten_bwd_us": round(pb_e, 2),
        "bwd_speedup_vs_pytorch": round(pb_e / rb_e, 3),
        "rattle_bwd_gbps": round(bytes_bwd / (rb_e * 1e-6) / 1e9, 2),
    })

    # CUDA Graph timing (pure hardware GPU execution, zero Python/alloc overhead)
    rf_g = time_graph(lambda st: cu.cuLaunchKernel(ff, gx, 1, 1, fkm["block_x"], 1, 1, 0, C.c_void_p(st), farr, C.c_void_p(0)))
    pf_g = time_graph(lambda st: F.softmax(tx, dim=-1))
    rb_g = time_graph(lambda st: cu.cuLaunchKernel(bf, gx, 1, 1, bkm["block_x"], 1, 1, 0, C.c_void_p(st), barr, C.c_void_p(0)))
    pb_g = time_graph(lambda st: torch.ops.aten._softmax_backward_data(tg, tp_ref, -1, torch.float32))
    bench_graph.append({
        "B": B, "N": N, "regime": reg, "kernel_fwd": fkm["name"],
        "rattle_fwd_us": round(rf_g, 2), "pytorch_fwd_us": round(pf_g, 2),
        "fwd_speedup_vs_pytorch": round(pf_g / rf_g, 3),
        "rattle_fwd_gbps": round(bytes_fwd / (rf_g * 1e-6) / 1e9, 2),
        "rattle_bwd_us": round(rb_g, 2), "pytorch_aten_bwd_us": round(pb_g, 2),
        "bwd_speedup_vs_pytorch": round(pb_g / rb_g, 3),
        "rattle_bwd_gbps": round(bytes_bwd / (rb_g * 1e-6) / 1e9, 2),
    })

report = {
    "schema": "rattle-gpu-fp32-softmax-v2-qualification-v1",
    "device": torch.cuda.get_device_name(0),
    "compute_capability": list(torch.cuda.get_device_capability(0)),
    "zero_ptxas_at_runtime": True,
    "proved_so_sha256": META["proved_so_sha256"],
    "nvdisasm_audit_12_kernels": nvdisasm_audit,
    "dram_roofline": roofline,
    "qualification_summary": {
        "row_lengths_tested": SIZES,
        "regimes_exercised": sorted(regimes_exercised),
        "total_rows_checked": total_rows_checked,
        "total_elements_checked": total_elems_checked,
        "oob_canary_corruptions": total_oob_corruptions,
        "unaligned_4b_fallback_regime": reg_ua,
        "unaligned_4b_max_err": unaligned_err,
        "global_max_abs_err_p_vs_fp64": global_max_abs_p,
        "global_max_prob_sum_err": global_max_sum_err,
        "global_max_norm_err_vjp": global_max_norm_dx,
        "global_max_norm_vjp_sum_err": global_max_norm_dx_sum,
        "theorem_vjp_bound_violations": theorem_bound_violations,
        "finite_diff_jacobian": fd_results,
        "bitwise_determinism_128x": det_results,
    },
    "causal_attention_qualification": causal_results,
    "per_size_qualification": size_results,
    "physical_silicon_mutants_6_regimes": silicon_mutants,
    "wallclock_benchmark_eager": bench_eager,
    "wallclock_benchmark_cuda_graph": bench_graph,
}
(WORK / "step4c_gpu_softmax_v2_report.json").write_text(json.dumps(report, indent=2) + "\n")
print("ROOFLINE:", json.dumps(roofline))
print("\n=== EAGER BENCHMARK (MATCHES V1 PROTOCOL) ===")
for r in bench_eager:
    print(f"({r['B']:4d},{r['N']:4d}) r{r['regime']} | Fwd: {r['rattle_fwd_us']:6.2f} vs {r['pytorch_fwd_us']:6.2f} ({r['fwd_speedup_vs_pytorch']:5.3f}x, {r['rattle_fwd_gbps']:5.1f} GB/s) | Bwd: {r['rattle_bwd_us']:6.2f} vs {r['pytorch_aten_bwd_us']:6.2f} ({r['bwd_speedup_vs_pytorch']:5.3f}x, {r['rattle_bwd_gbps']:5.1f} GB/s)")
print("\n=== CUDA-GRAPH BENCHMARK (PURE GPU HARDWARE TIME, 0 PYTHON/ALLOC OVERHEAD) ===")
for r in bench_graph:
    print(f"({r['B']:4d},{r['N']:4d}) r{r['regime']} | Fwd: {r['rattle_fwd_us']:6.2f} vs {r['pytorch_fwd_us']:6.2f} ({r['fwd_speedup_vs_pytorch']:5.3f}x, {r['rattle_fwd_gbps']:5.1f} GB/s) | Bwd: {r['rattle_bwd_us']:6.2f} vs {r['pytorch_aten_bwd_us']:6.2f} ({r['bwd_speedup_vs_pytorch']:5.3f}x, {r['rattle_bwd_gbps']:5.1f} GB/s)")
print("\nQUAL SUMMARY:", json.dumps(report["qualification_summary"], indent=2))
print("MUTANTS 6/6:", json.dumps(silicon_mutants, indent=2))
