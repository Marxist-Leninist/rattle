#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Physical NVIDIA GTX 1650 (sm_75) Silicon Characterization:
  1A. Hardware SFU (MUFU.EX2, MUFU.RCP) & IEEE-754 FADD/FMUL/FFMA/FMNMX ULP/FTZ/special-value probe
  1B. Independent physical GTX 1650 silicon launch & qualification of Dot's committed
      warp32 (768 B) and block256 (1,408 B) direct-SASS FP32 softmax+VJP cubins.
"""
import base64
import ctypes as C
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

WORK = Path("/tmp/gpu_fp32_softmax_20261226")
WORK.mkdir(parents=True, exist_ok=True)

w32_bytes = (WORK / "dot_warp32.cubin").read_bytes()
b256_bytes = (WORK / "dot_block256.cubin").read_bytes()
assert hashlib.sha256(w32_bytes).hexdigest() == "173a24ffa7c0a4be7fe283300da58b315b43bd48d370a77f1eaefbaa81d428d9"
assert hashlib.sha256(b256_bytes).hexdigest() == "408e3117afe993325eb9f1397751607fed7db50eea4d50b7b37fb8be97406a36"

torch.cuda.init()
_ = torch.zeros(1, device="cuda")
torch.cuda.synchronize()
cu = C.CDLL("libcuda.so.1")


def cu_chk(rc, msg=""):
    if rc != 0:
        raise RuntimeError(f"CUDA driver error {rc}: {msg}")


def load_mod(cubin_bytes):
    mod = C.c_void_p()
    cu_chk(cu.cuModuleLoadData(C.byref(mod), cubin_bytes), "cuModuleLoadData")
    return mod


def get_fn(mod, name):
    fn = C.c_void_p()
    cu_chk(cu.cuModuleGetFunction(C.byref(fn), mod, name.encode()), f"getfn {name}")
    return fn


def launch(fn, grid, block, params, smem=0):
    arr = (C.c_void_p * len(params))(*[C.cast(C.byref(p), C.c_void_p) for p in params])
    cu_chk(
        cu.cuLaunchKernel(
            fn, grid[0], grid[1], grid[2], block[0], block[1], block[2],
            smem, C.c_void_p(0), arr, C.c_void_p(0),
        ),
        "cuLaunchKernel",
    )
    cu_chk(cu.cuCtxSynchronize(), "cuCtxSynchronize")


PTX_PROBE = """
.version 8.0
.target sm_75
.address_size 64

.visible .entry probe_ex2_rcp(
    .param .u64 p_in,
    .param .u64 p_ex2,
    .param .u64 p_rcp_approx,
    .param .u64 p_rcp_rn,
    .param .u32 p_n
) {
    .reg .u32 %r_tid, %r_ntid, %r_ctaid, %idx, %n;
    .reg .pred %p;
    .reg .u64 %off, %a_in, %a_e, %a_ra, %a_rr, %base;
    .reg .f32 %x, %e, %ra, %rr;

    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_ntid, %ntid.x;
    mov.u32 %r_ctaid, %ctaid.x;
    mad.lo.u32 %idx, %r_ctaid, %r_ntid, %r_tid;
    ld.param.u32 %n, [p_n];
    setp.ge.u32 %p, %idx, %n;
    @%p bra DONE;

    mul.wide.u32 %off, %idx, 4;
    ld.param.u64 %base, [p_in];
    add.u64 %a_in, %base, %off;
    ld.global.f32 %x, [%a_in];

    ex2.approx.ftz.f32 %e, %x;
    rcp.approx.ftz.f32 %ra, %x;
    rcp.rn.f32 %rr, %x;

    ld.param.u64 %base, [p_ex2]; add.u64 %a_e, %base, %off; st.global.f32 [%a_e], %e;
    ld.param.u64 %base, [p_rcp_approx]; add.u64 %a_ra, %base, %off; st.global.f32 [%a_ra], %ra;
    ld.param.u64 %base, [p_rcp_rn]; add.u64 %a_rr, %base, %off; st.global.f32 [%a_rr], %rr;
DONE:
    ret;
}

.visible .entry probe_fp32_arith(
    .param .u64 p_a,
    .param .u64 p_b,
    .param .u64 p_c,
    .param .u64 p_add,
    .param .u64 p_mul,
    .param .u64 p_fma,
    .param .u64 p_max,
    .param .u32 p_n
) {
    .reg .u32 %r_tid, %r_ntid, %r_ctaid, %idx, %n;
    .reg .pred %p;
    .reg .u64 %off, %base, %addr;
    .reg .f32 %a, %b, %c, %radd, %rmul, %rfma, %rmax;

    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_ntid, %ntid.x;
    mov.u32 %r_ctaid, %ctaid.x;
    mad.lo.u32 %idx, %r_ctaid, %r_ntid, %r_tid;
    ld.param.u32 %n, [p_n];
    setp.ge.u32 %p, %idx, %n;
    @%p bra DONE;

    mul.wide.u32 %off, %idx, 4;
    ld.param.u64 %base, [p_a]; add.u64 %addr, %base, %off; ld.global.f32 %a, [%addr];
    ld.param.u64 %base, [p_b]; add.u64 %addr, %base, %off; ld.global.f32 %b, [%addr];
    ld.param.u64 %base, [p_c]; add.u64 %addr, %base, %off; ld.global.f32 %c, [%addr];

    add.rn.f32 %radd, %a, %b;
    mul.rn.f32 %rmul, %a, %b;
    fma.rn.f32 %rfma, %a, %b, %c;
    max.f32 %rmax, %a, %b;

    ld.param.u64 %base, [p_add]; add.u64 %addr, %base, %off; st.global.f32 [%addr], %radd;
    ld.param.u64 %base, [p_mul]; add.u64 %addr, %base, %off; st.global.f32 [%addr], %rmul;
    ld.param.u64 %base, [p_fma]; add.u64 %addr, %base, %off; st.global.f32 [%addr], %rfma;
    ld.param.u64 %base, [p_max]; add.u64 %addr, %base, %off; st.global.f32 [%addr], %rmax;
DONE:
    ret;
}
"""
(WORK / "sfu_probe.ptx").write_text(PTX_PROBE)
subprocess.run(
    ["/usr/local/cuda/bin/ptxas", "-arch=sm_75", "-O3", str(WORK / "sfu_probe.ptx"), "-o", str(WORK / "sfu_probe.cubin")],
    check=True,
)
dis_probe = subprocess.check_output(["/usr/local/cuda/bin/nvdisasm", str(WORK / "sfu_probe.cubin")], text=True)
has_mufu_ex2 = "MUFU.EX2" in dis_probe
has_mufu_rcp = "MUFU.RCP" in dis_probe
assert has_mufu_ex2 and has_mufu_rcp, "Expected MUFU.EX2 and MUFU.RCP in probe disassembly"

mod_probe = load_mod((WORK / "sfu_probe.cubin").read_bytes())
fn_sfu = get_fn(mod_probe, "probe_ex2_rcp")
fn_arith = get_fn(mod_probe, "probe_fp32_arith")


def fp32_ulp_dist(got_f32, ref_f64):
    ref_f32 = ref_f64.astype(np.float32)
    g_u = got_f32.view(np.uint32).astype(np.int64)
    r_u = ref_f32.view(np.uint32).astype(np.int64)
    g_o = np.where(g_u < 0x80000000, g_u, 0x80000000 - g_u)
    r_o = np.where(r_u < 0x80000000, r_u, 0x80000000 - r_u)
    return np.abs(g_o - r_o)


def run_sfu_batch(arr_f32):
    n = len(arr_f32)
    t_in = torch.from_numpy(arr_f32.copy()).cuda()
    t_e = torch.empty(n, dtype=torch.float32, device="cuda")
    t_ra = torch.empty(n, dtype=torch.float32, device="cuda")
    t_rr = torch.empty(n, dtype=torch.float32, device="cuda")
    grid = ((n + 255) // 256, 1, 1)
    launch(
        fn_sfu, grid, (256, 1, 1),
        [
            C.c_uint64(t_in.data_ptr()),
            C.c_uint64(t_e.data_ptr()),
            C.c_uint64(t_ra.data_ptr()),
            C.c_uint64(t_rr.data_ptr()),
            C.c_uint32(n),
        ],
    )
    return t_e.cpu().numpy(), t_ra.cpu().numpy(), t_rr.cpu().numpy()


rng = np.random.default_rng(20261226)

# 1) MUFU.EX2 active softmax normal domain y in [-126.0, 0.0] (524,288 inputs)
ex2_active = np.concatenate([
    np.linspace(-126.0, 0.0, 400000, dtype=np.float32),
    np.arange(-126, 1, dtype=np.float32),
    -np.logspace(-7, 2.09, 100000, dtype=np.float32),
    rng.uniform(-126.0, 0.0, 24161).astype(np.float32),
])
ex2_active = np.clip(ex2_active, np.float32(-126.0), np.float32(0.0))
ex2_active_sorted = np.sort(ex2_active)
got_e, _, _ = run_sfu_batch(ex2_active_sorted)
ref_e64 = np.exp2(ex2_active_sorted.astype(np.float64))
ulp_e = fp32_ulp_dist(got_e, ref_e64)
rel_e = np.abs(got_e.astype(np.float64) - ref_e64) / np.maximum(ref_e64, 1e-300)
abs_e = np.abs(got_e.astype(np.float64) - ref_e64)
idx_max_ulp = int(np.argmax(ulp_e))
idx_max_rel = int(np.argmax(rel_e))
mono_viol_ex2 = int(np.sum(got_e[1:] < got_e[:-1]))

# Subnormal cliff y in [-150.0, -126.0] (131,072 inputs)
ex2_sub = np.linspace(-150.0, -126.0, 131072, dtype=np.float32)
got_esub, _, _ = run_sfu_batch(ex2_sub)
ref_esub64 = np.exp2(ex2_sub.astype(np.float64))
max_abs_esub = float(np.max(np.abs(got_esub.astype(np.float64) - ref_esub64)))
sub_flushed_zero_count = int(np.sum(got_esub == 0.0))
first_nonzero_sub_y = float(ex2_sub[np.argmax(got_esub > 0.0)]) if np.any(got_esub > 0.0) else None

# Special values for EX2 and RCP
specials_u32 = np.array([
    0x00000000,  # +0.0
    0x80000000,  # -0.0
    0x3F800000,  # +1.0
    0xBF800000,  # -1.0
    0x00000001,  # smallest +subnormal
    0x007FFFFF,  # largest +subnormal
    0x00800000,  # smallest +normal 2^-126
    0x7F7FFFFF,  # FLT_MAX
    0x7F800000,  # +inf
    0xFF800000,  # -inf
    0x7FC00000,  # qNaN
    0xC2FC0000,  # -126.0
    0xC2FE0000,  # -127.0
    0xC3150000,  # -149.0
], dtype=np.uint32)
sp_f32 = specials_u32.view(np.float32)
sp_e, sp_ra, sp_rr = run_sfu_batch(sp_f32)
specials_report = []
for i, u in enumerate(specials_u32):
    specials_report.append({
        "in_hex": f"0x{int(u):08x}",
        "in_val": str(float(sp_f32[i])),
        "ex2_hex": f"0x{int(sp_e[i:i+1].view(np.uint32)[0]):08x}",
        "rcp_approx_hex": f"0x{int(sp_ra[i:i+1].view(np.uint32)[0]):08x}",
        "rcp_rn_hex": f"0x{int(sp_rr[i:i+1].view(np.uint32)[0]):08x}",
    })

# 2) MUFU.RCP active softmax denominator S in [1.0, 4096.0] (524,288 inputs)
rcp_active = np.concatenate([
    np.arange(1, 4097, dtype=np.float32),
    np.linspace(1.0, 4096.0, 400000, dtype=np.float32),
    np.logspace(0, 3.612, 100000, dtype=np.float32),
    np.float32(1.0) + np.arange(0, 20192, dtype=np.float32) * np.float32(2**-23),
])
rcp_active = np.clip(rcp_active, np.float32(1.0), np.float32(4096.0))
rcp_active_sorted = np.sort(rcp_active)
_, got_ra, got_rr = run_sfu_batch(rcp_active_sorted)
ref_r64 = 1.0 / rcp_active_sorted.astype(np.float64)
ulp_ra = fp32_ulp_dist(got_ra, ref_r64)
ulp_rr = fp32_ulp_dist(got_rr, ref_r64)
# For x > 0 the relative error of y vs 1/x is |x*y - 1|.
# Two binary32 numbers have an exact binary64 product. Near 1 the
# subtraction is also exact. Keep the ULP and relative witnesses separate.
def rcp_relative(x, y):
    prod = x.astype(np.float64) * y.astype(np.float64)
    if not np.all((prod >= 0.5) & (prod <= 2.0)):
        raise ValueError("non-finite or grossly inaccurate reciprocal")
    return np.abs(prod - 1.0)


rel_ra = rcp_relative(rcp_active_sorted, got_ra)
rel_rr = rcp_relative(rcp_active_sorted, got_rr)
idx_rel_ra = int(np.argmax(rel_ra))
idx_rel_rr = int(np.argmax(rel_rr))
idx_max_ra = int(np.argmax(ulp_ra))
idx_max_rr = int(np.argmax(ulp_rr))
pow2_vals = np.array([2.0**k for k in range(0, 13)], dtype=np.float32)
_, got_pow2_ra, _ = run_sfu_batch(pow2_vals)
pow2_ra_exact = bool(np.all(got_pow2_ra == (1.0 / pow2_vals.astype(np.float64)).astype(np.float32)))

# 3) IEEE-754 FADD / FMUL / FFMA / FMNMX conformance on GTX 1650 (131,072 inputs)
N_AR = 131072
a_ar = rng.normal(0.0, 10.0, N_AR).astype(np.float32)
b_ar = rng.normal(0.0, 10.0, N_AR).astype(np.float32)
c_ar = rng.normal(0.0, 10.0, N_AR).astype(np.float32)
a_ar[:8] = np.array([1.0, 1.0 + 2**-23, -np.inf, 0.0, -0.0, np.float32(2**-126), 1e30, -88.0], dtype=np.float32)
b_ar[:8] = np.array([2**-24, 2**-24, -5.0, -0.0, 0.0, np.float32(2**-127), 1e30, -88.0], dtype=np.float32)
c_ar[:8] = np.array([0.0, 0.0, 1.0, -0.0, 0.0, 0.0, -1e30, 0.0], dtype=np.float32)

ta = torch.from_numpy(a_ar).cuda()
tb = torch.from_numpy(b_ar).cuda()
tc = torch.from_numpy(c_ar).cuda()
tadd = torch.empty(N_AR, dtype=torch.float32, device="cuda")
tmul = torch.empty(N_AR, dtype=torch.float32, device="cuda")
tfma = torch.empty(N_AR, dtype=torch.float32, device="cuda")
tmax = torch.empty(N_AR, dtype=torch.float32, device="cuda")
launch(
    fn_arith, ((N_AR + 255) // 256, 1, 1), (256, 1, 1),
    [
        C.c_uint64(ta.data_ptr()), C.c_uint64(tb.data_ptr()), C.c_uint64(tc.data_ptr()),
        C.c_uint64(tadd.data_ptr()), C.c_uint64(tmul.data_ptr()),
        C.c_uint64(tfma.data_ptr()), C.c_uint64(tmax.data_ptr()), C.c_uint32(N_AR),
    ],
)
g_add = tadd.cpu().numpy()
g_mul = tmul.cpu().numpy()
g_fma = tfma.cpu().numpy()
g_max = tmax.cpu().numpy()
add_exact_bits = int(np.sum(g_add.view(np.uint32) == (a_ar + b_ar).view(np.uint32)))
mul_exact_bits = int(np.sum(g_mul.view(np.uint32) == (a_ar * b_ar).view(np.uint32)))
max_exact_bits = int(np.sum(g_max.view(np.uint32) == np.maximum(a_ar, b_ar).view(np.uint32)))
libm = C.CDLL("libm.so.6")
libm.fmaf.argtypes = [C.c_float, C.c_float, C.c_float]
libm.fmaf.restype = C.c_float
fma_ref_4k = np.array(
    [
        np.float32(libm.fmaf(float(a_ar[i]), float(b_ar[i]), float(c_ar[i])))
        for i in range(4096)
    ],
    dtype=np.float32,
)
fma_4k_exact = int(np.sum(g_fma[:4096].view(np.uint32) == fma_ref_4k.view(np.uint32)))

sfu_report = {
    "device": torch.cuda.get_device_name(0),
    "compute_capability": list(torch.cuda.get_device_capability(0)),
    "nvdisasm_verified": {"has_MUFU_EX2": has_mufu_ex2, "has_MUFU_RCP": has_mufu_rcp},
    "mufu_ex2_active_neg126_to_0": {
        "n_inputs": int(len(ex2_active_sorted)),
        "max_ulp": int(ulp_e[idx_max_ulp]),
        "mean_ulp": float(np.mean(ulp_e)),
        "max_rel_err": float(rel_e[idx_max_rel]),
        "max_abs_err": float(np.max(abs_e)),
        "worst_ulp_in_hex": f"0x{int(ex2_active_sorted[idx_max_ulp:idx_max_ulp+1].view(np.uint32)[0]):08x}",
        "worst_ulp_in_val": float(ex2_active_sorted[idx_max_ulp]),
        "monotonicity_violations": mono_viol_ex2,
        "ex2_0_exact_1": bool(sp_e[0] == 1.0 and sp_e[1] == 1.0),
        "ex2_ninf_exact_0": bool(sp_e[9] == 0.0),
    },
    "mufu_ex2_subnormal_cliff_neg150_to_neg126": {
        "n_inputs": int(len(ex2_sub)),
        "max_abs_err_due_to_ftz": max_abs_esub,
        "flushed_to_zero_count": sub_flushed_zero_count,
        "first_nonzero_y": first_nonzero_sub_y,
    },
    "mufu_rcp_active_1_to_4096": {
        "n_inputs": int(len(rcp_active_sorted)),
        "approx_ftz_max_ulp": int(ulp_ra[idx_max_ra]),
        "approx_ftz_mean_ulp": float(np.mean(ulp_ra)),
        "approx_ftz_max_rel_err": float(rel_ra[idx_rel_ra]),
        "approx_ftz_max_rel_in_val": float(rcp_active_sorted[idx_rel_ra]),
        "approx_ftz_max_rel_out_val": float(got_ra[idx_rel_ra]),
        "approx_ftz_worst_in_hex": f"0x{int(rcp_active_sorted[idx_max_ra:idx_max_ra+1].view(np.uint32)[0]):08x}",
        "approx_ftz_worst_in_val": float(rcp_active_sorted[idx_max_ra]),
        "approx_ftz_pow2_exact": pow2_ra_exact,
        "rcp_rn_max_ulp": int(ulp_rr[idx_max_rr]),
        "rcp_rn_max_rel_err": float(rel_rr[idx_rel_rr]),
        "rcp_rn_max_rel_in_val": float(rcp_active_sorted[idx_rel_rr]),
        "rcp_rn_max_rel_out_val": float(got_rr[idx_rel_rr]),
    },
    "ieee754_basic_ops_gtx1650": {
        "n_inputs": N_AR,
        "fadd_exact_bits": add_exact_bits,
        "fmul_exact_bits": mul_exact_bits,
        "fmnmx_exact_bits": max_exact_bits,
        "ffma_4k_exact_bits_vs_math_fma": fma_4k_exact,
    },
    "specials": specials_report,
}


def ref_softmax_vjp_f64(x, g):
    x64 = x.astype(np.float64)
    g64 = g.astype(np.float64)
    m = np.max(x64)
    e = np.exp(x64 - m)
    p = e / np.sum(e)
    dot = np.sum(p * g64)
    v = p * (g64 - dot)
    return p, v


def qualify_dot_cubin(name, cubin_bytes, entry, n_lanes):
    mod = load_mod(cubin_bytes)
    fn = get_fn(mod, entry)
    cpath = WORK / f"dot_{name}.cubin"
    dis = subprocess.check_output(["/usr/local/cuda/bin/nvdisasm", str(cpath)], text=True)

    cases = []
    cases.append(("all_zero", np.zeros(n_lanes, np.float32), np.ones(n_lanes, np.float32)))
    cases.append(("all_equal_32", np.full(n_lanes, 32.0, np.float32), np.linspace(-1000, 1000, n_lanes, dtype=np.float32)))
    cases.append(("all_equal_neg32", np.full(n_lanes, -32.0, np.float32), np.linspace(-1e5, 1e5, n_lanes, dtype=np.float32)))
    x1 = np.full(n_lanes, -32.0, np.float32); x1[0] = 32.0
    cases.append(("onehot_lane0", x1, rng.uniform(-1e4, 1e4, n_lanes).astype(np.float32)))
    x2 = np.full(n_lanes, -32.0, np.float32); x2[-1] = 32.0
    cases.append(("onehot_last", x2, rng.uniform(-1e4, 1e4, n_lanes).astype(np.float32)))
    x3 = np.where(np.arange(n_lanes) % 2 == 0, 32.0, -32.0).astype(np.float32)
    g3 = np.where(np.arange(n_lanes) % 2 == 0, 1e6, -1e6).astype(np.float32)
    cases.append(("alt_pm32_cancel_g", x3, g3))
    xg = rng.uniform(-15.0, 15.0, n_lanes).astype(np.float32)
    gg = rng.uniform(-100.0, 100.0, n_lanes).astype(np.float32)
    cases.append(("gauge_base", xg, gg))
    cases.append(("gauge_plus15", (xg + np.float32(15.0)), gg))
    for i in range(2040):
        mode = i % 4
        if mode == 0:
            x = rng.uniform(-32.0, 32.0, n_lanes).astype(np.float32)
            g = rng.uniform(-1e5, 1e5, n_lanes).astype(np.float32)
        elif mode == 1:
            x = np.clip(rng.normal(0.0, 6.0, n_lanes), -32.0, 32.0).astype(np.float32)
            g = rng.normal(0.0, 10.0, n_lanes).astype(np.float32)
        elif mode == 2:
            x = np.clip(rng.normal(0.0, 0.5, n_lanes), -32.0, 32.0).astype(np.float32)
            g = rng.uniform(-1.0, 1.0, n_lanes).astype(np.float32)
        else:
            x = np.clip(rng.choice([-30.0, -10.0, 0.0, 10.0, 30.0], size=n_lanes) + rng.normal(0, 0.2, n_lanes), -32.0, 32.0).astype(np.float32)
            g = rng.uniform(-1000.0, 1000.0, n_lanes).astype(np.float32)
        cases.append((f"rand_{i}", x, g))

    CANARY_N = 64
    CANARY_VAL = np.float32(123456.75)
    t_xg = torch.empty(n_lanes * 2, dtype=torch.float32, device="cuda")
    t_pv_full = torch.full((n_lanes * 2 + 2 * CANARY_N,), float(CANARY_VAL), dtype=torch.float32, device="cuda")
    pv_ptr = t_pv_full.data_ptr() + CANARY_N * 4

    max_abs_p = 0.0
    max_ulp_p = 0
    max_sum_err = 0.0
    max_abs_v = 0.0
    max_rel_v = 0.0
    max_v_sum_err = 0.0
    nan_count = 0
    oob_corrupted = 0
    saved_gauge = {}

    for cname, x, g in cases:
        xg_arr = np.empty(n_lanes * 2, dtype=np.float32)
        xg_arr[0::2] = x
        xg_arr[1::2] = g
        t_xg.copy_(torch.from_numpy(xg_arr))
        t_pv_full[:CANARY_N].fill_(float(CANARY_VAL))
        t_pv_full[CANARY_N + n_lanes * 2:].fill_(float(CANARY_VAL))
        launch(fn, (1, 1, 1), (n_lanes, 1, 1), [C.c_uint64(t_xg.data_ptr()), C.c_uint64(pv_ptr)])
        full_cpu = t_pv_full.cpu().numpy()
        if not (np.all(full_cpu[:CANARY_N] == CANARY_VAL) and np.all(full_cpu[CANARY_N + n_lanes * 2:] == CANARY_VAL)):
            oob_corrupted += 1
        pv = full_cpu[CANARY_N : CANARY_N + n_lanes * 2]
        p_got = pv[0::2]
        v_got = pv[1::2]
        if not (np.all(np.isfinite(p_got)) and np.all(np.isfinite(v_got))):
            nan_count += 1
            continue
        p_ref, v_ref = ref_softmax_vjp_f64(x, g)
        ap = float(np.max(np.abs(p_got.astype(np.float64) - p_ref)))
        up = int(np.max(fp32_ulp_dist(p_got, p_ref)))
        se = float(abs(np.sum(p_got.astype(np.float64)) - 1.0))
        av = float(np.max(np.abs(v_got.astype(np.float64) - v_ref)))
        rv = av / max(float(np.max(np.abs(g.astype(np.float64)))), 1.0)
        vse = float(abs(np.sum(v_got.astype(np.float64)))) / max(float(np.max(np.abs(g.astype(np.float64)))), 1.0)
        if ap > max_abs_p:
            max_abs_p = ap
        if up > max_ulp_p:
            max_ulp_p = up
        if se > max_sum_err:
            max_sum_err = se
        if av > max_abs_v:
            max_abs_v = av
        if rv > max_rel_v:
            max_rel_v = rv
        if vse > max_v_sum_err:
            max_v_sum_err = vse
        if cname in ("gauge_base", "gauge_plus15"):
            saved_gauge[cname] = (p_got.copy(), v_got.copy())

    gauge_p_diff = float(np.max(np.abs(saved_gauge["gauge_base"][0] - saved_gauge["gauge_plus15"][0])))
    gauge_v_diff = float(np.max(np.abs(saved_gauge["gauge_base"][1] - saved_gauge["gauge_plus15"][1])))

    xg0 = np.empty(n_lanes * 2, dtype=np.float32)
    xg0[0::2] = cases[10][1]
    xg0[1::2] = cases[10][2]
    t_xg.copy_(torch.from_numpy(xg0))
    launch(fn, (1, 1, 1), (n_lanes, 1, 1), [C.c_uint64(t_xg.data_ptr()), C.c_uint64(pv_ptr)])
    ref_bits = t_pv_full[CANARY_N : CANARY_N + n_lanes * 2].cpu().numpy().tobytes()
    det_matches = 0
    for _ in range(128):
        launch(fn, (1, 1, 1), (n_lanes, 1, 1), [C.c_uint64(t_xg.data_ptr()), C.c_uint64(pv_ptr)])
        if t_pv_full[CANARY_N : CANARY_N + n_lanes * 2].cpu().numpy().tobytes() == ref_bits:
            det_matches += 1

    stress_max_abs_p = 0.0
    stress_nan = 0
    for _ in range(256):
        x = rng.uniform(-500.0, 500.0, n_lanes).astype(np.float32)
        g = rng.uniform(-100.0, 100.0, n_lanes).astype(np.float32)
        xg_arr = np.empty(n_lanes * 2, dtype=np.float32)
        xg_arr[0::2] = x
        xg_arr[1::2] = g
        t_xg.copy_(torch.from_numpy(xg_arr))
        launch(fn, (1, 1, 1), (n_lanes, 1, 1), [C.c_uint64(t_xg.data_ptr()), C.c_uint64(pv_ptr)])
        pv = t_pv_full[CANARY_N : CANARY_N + n_lanes * 2].cpu().numpy()
        p_got, v_got = pv[0::2], pv[1::2]
        if not (np.all(np.isfinite(p_got)) and np.all(np.isfinite(v_got))):
            stress_nan += 1
        else:
            p_ref, _ = ref_softmax_vjp_f64(x, g)
            ap = float(np.max(np.abs(p_got.astype(np.float64) - p_ref)))
            if ap > stress_max_abs_p:
                stress_max_abs_p = ap

    return {
        "entry": entry,
        "cubin_sha256": hashlib.sha256(cubin_bytes).hexdigest(),
        "cubin_bytes": len(cubin_bytes),
        "n_lanes": n_lanes,
        "nvdisasm_lines": len(dis.splitlines()),
        "contract_rows_tested": len(cases),
        "contract_nan_or_inf_rows": nan_count,
        "oob_canary_corruptions": oob_corrupted,
        "max_abs_err_p_vs_fp64": max_abs_p,
        "max_ulp_err_p_vs_fp64": max_ulp_p,
        "max_prob_sum_err": max_sum_err,
        "max_abs_err_vjp_vs_fp64": max_abs_v,
        "max_norm_err_vjp_vs_fp64": max_rel_v,
        "max_norm_vjp_sum_err": max_v_sum_err,
        "gauge_shift_15_max_p_diff": gauge_p_diff,
        "gauge_shift_15_max_v_diff": gauge_v_diff,
        "bitwise_determinism_128x": f"{det_matches}/128",
        "outside_contract_stress_256_max_abs_p": stress_max_abs_p,
        "outside_contract_stress_256_nan_rows": stress_nan,
    }


dot_qual = {
    "warp32": qualify_dot_cubin("warp32", w32_bytes, "softmax_warp32", 32),
    "block256": qualify_dot_cubin("block256", b256_bytes, "softmax_block256", 256),
}

out = {
    "sfu_silicon_characterization": sfu_report,
    "dot_cubins_physical_gtx1650_qualification": dot_qual,
}
(WORK / "step1_silicon_report.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
