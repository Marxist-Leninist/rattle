#!/usr/bin/env python3
import ctypes
import os
import hashlib
import json
import math
import pathlib
import subprocess
import time
import numpy as np

R = os.environ.get("RATTLE_BIN", "rattle")
PROF = json.loads(pathlib.Path(os.environ["RATTLE_PROFILE"]).read_text())
HOST_LOGIC = os.environ["RATTLE_HOST_LOGIC"]
VCHK = os.environ["RATTLE_VCHK"]
HASHES = os.environ["RATTLE_HASHES"]
WORK = pathlib.Path(os.environ.get("DBLOCK_WORK", "."))
SO_PATH = WORK / "dblock_engine_proved.so"

logic_args = ["--checked-logic", VCHK, "--logic-hashes", HASHES]
for name, folder in PROF["logic"]:
    logic_args += ["--logic", f"{name}={folder}"]
logic_args += ["--logic", f"RattleLinuxHost={HOST_LOGIC}"]

CAP = 16384
FP = ctypes.POINTER(ctypes.c_float)
U64P = ctypes.POINTER(ctypes.c_uint64)

def pad_f32(arr):
    buf = np.zeros(CAP, dtype=np.float32)
    flat = np.ascontiguousarray(arr, dtype=np.float32).ravel()
    assert flat.size <= CAP
    buf[:flat.size] = flat
    return buf

def fptr(buf):
    return buf.ctypes.data_as(FP)

lib = ctypes.CDLL(str(SO_PATH))

# Bind all 8 exported C symbols
gemm_fwd = lib.rattle_dblock_gemm_fwd
gemm_fwd.argtypes = [FP, FP, FP, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64]
gemm_fwd.restype = ctypes.c_int64

gemm_bwd_dx = lib.rattle_dblock_gemm_bwd_dx
gemm_bwd_dx.argtypes = [FP, FP, FP, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64]
gemm_bwd_dx.restype = ctypes.c_int64

gemm_bwd_dw = lib.rattle_dblock_gemm_bwd_dw
gemm_bwd_dw.argtypes = [FP, FP, FP, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64]
gemm_bwd_dw.restype = ctypes.c_int64

edm_euler = lib.rattle_dblock_edm_euler_step
edm_euler.argtypes = [FP, FP, FP, ctypes.c_float, ctypes.c_float, ctypes.c_uint64]
edm_euler.restype = ctypes.c_int64

snr_mse = lib.rattle_dblock_snr_mse_fwd_bwd
snr_mse.argtypes = [FP, FP, FP, FP, ctypes.c_float, ctypes.c_float, ctypes.c_uint64]
snr_mse.restype = ctypes.c_int64

adamw = lib.rattle_dblock_adamw_step
adamw.argtypes = [FP, FP, FP, FP, ctypes.c_float, ctypes.c_float, ctypes.c_float,
                  ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_uint64]
adamw.restype = ctypes.c_int64

check_2t = lib.rattle_dblock_check_2t_mask
check_2t.argtypes = [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64]
check_2t.restype = ctypes.c_int64

budget_check = lib.rattle_dblock_budget_check
budget_check.argtypes = [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, U64P]
budget_check.restype = ctypes.c_int64

receipt = {
    "so_path": str(SO_PATH),
    "so_sha256": hashlib.sha256(SO_PATH.read_bytes()).hexdigest(),
    "so_size_bytes": SO_PATH.stat().st_size,
    "axioms_sha256": hashlib.sha256((WORK / "dblock_engine_proved.so.axioms").read_bytes()).hexdigest(),
    "exported_symbols": [
        "rattle_dblock_gemm_fwd",
        "rattle_dblock_gemm_bwd_dx",
        "rattle_dblock_gemm_bwd_dw",
        "rattle_dblock_edm_euler_step",
        "rattle_dblock_snr_mse_fwd_bwd",
        "rattle_dblock_adamw_step",
        "rattle_dblock_check_2t_mask",
        "rattle_dblock_budget_check",
    ],
    "tests": {},
    "mutants": {},
}

rng = np.random.default_rng(20261225)

# =============================================================================
# 1. Exact numerical parity on all 8 exports vs independent FP64 NumPy reference
# =============================================================================
print("=== 1. Numerical Parity Tests (D=64, T=32..64) ===")
M, K, N = 32, 64, 64
A = rng.standard_normal((M, K)).astype(np.float32) * 0.3
W = rng.standard_normal((K, N)).astype(np.float32) * 0.3
dOut = rng.standard_normal((M, N)).astype(np.float32) * 0.3

A_b, W_b, C_b = pad_f32(A), pad_f32(W), pad_f32(np.zeros((M, N)))
rc = gemm_fwd(fptr(A_b), fptr(W_b), fptr(C_b), M, K, N, 0)
assert rc == 0
C_ref = (A.astype(np.float64) @ W.astype(np.float64)).astype(np.float32)
err_fwd = float(np.max(np.abs(C_b[:M*N].reshape(M, N) - C_ref)))
# Test accum=1
rc2 = gemm_fwd(fptr(A_b), fptr(W_b), fptr(C_b), M, K, N, 1)
assert rc2 == 0
err_fwd_acc = float(np.max(np.abs(C_b[:M*N].reshape(M, N) - 2.0 * C_ref)))
assert err_fwd < 2e-6 and err_fwd_acc < 4e-6
print(f"  gemm_fwd (32x64 @ 64x64): max_err={err_fwd:.2e}, accum_err={err_fwd_acc:.2e} PASS")

dOut_b, dX_b, dW_b = pad_f32(dOut), pad_f32(np.zeros((M, K))), pad_f32(np.zeros((K, N)))
assert gemm_bwd_dx(fptr(dOut_b), fptr(W_b), fptr(dX_b), M, K, N, 0) == 0
assert gemm_bwd_dw(fptr(A_b), fptr(dOut_b), fptr(dW_b), M, K, N, 0) == 0
dX_ref = (dOut.astype(np.float64) @ W.astype(np.float64).T).astype(np.float32)
dW_ref = (A.astype(np.float64).T @ dOut.astype(np.float64)).astype(np.float32)
err_dx = float(np.max(np.abs(dX_b[:M*K].reshape(M, K) - dX_ref)))
err_dw = float(np.max(np.abs(dW_b[:K*N].reshape(K, N) - dW_ref)))
assert err_dx < 2e-6 and err_dw < 2e-6
print(f"  gemm_bwd_dx / bwd_dw: dx_err={err_dx:.2e}, dw_err={err_dw:.2e} PASS")

# EDM Euler step
n_vec = 2048
x_v = rng.standard_normal(n_vec).astype(np.float32)
d_v = rng.standard_normal(n_vec).astype(np.float32)
x_b, d_b, out_b = pad_f32(x_v), pad_f32(d_v), pad_f32(np.zeros(n_vec))
sc, sn = 2.5, 1.25
assert edm_euler(fptr(x_b), fptr(d_b), fptr(out_b), sc, sn, n_vec) == 0
euler_ref = x_v + (sn - sc) * (x_v - d_v) / sc
err_euler = float(np.max(np.abs(out_b[:n_vec] - euler_ref)))
assert err_euler < 1e-6
print(f"  edm_euler_step (n={n_vec}): max_err={err_euler:.2e} PASS")

# Bounded-SNR MSE fwd + bwd
pred_v = rng.standard_normal(n_vec).astype(np.float32)
targ_v = rng.standard_normal(n_vec).astype(np.float32)
pred_b, targ_b, gp_b = pad_f32(pred_v), pad_f32(targ_v), pad_f32(np.zeros(n_vec))
out_loss = np.zeros(4, dtype=np.float32)
sigma, sd = 1.5, 0.5
assert snr_mse(fptr(pred_b), fptr(targ_b), fptr(gp_b), fptr(out_loss), sigma, sd, n_vec) == 0
w_ref = (sd * sd) / (sigma * sigma + sd * sd)
loss_ref = w_ref * float(np.mean((pred_v.astype(np.float64) - targ_v.astype(np.float64)) ** 2))
gp_ref = (2.0 * w_ref / n_vec) * (pred_v - targ_v)
err_loss = abs(float(out_loss[0]) - loss_ref)
err_gp = float(np.max(np.abs(gp_b[:n_vec] - gp_ref)))
assert err_loss < 2e-6 and err_gp < 1e-6
print(f"  snr_mse_fwd_bwd: loss_err={err_loss:.2e}, grad_err={err_gp:.2e}, w_norm={out_loss[1]:.6f} PASS")

# Decoupled AdamW step (also validates 24-iter Newton-Raphson sqrt accuracy!)
p_v = rng.standard_normal(n_vec).astype(np.float32)
g_v = rng.standard_normal(n_vec).astype(np.float32) * 0.1
m_v = rng.standard_normal(n_vec).astype(np.float32) * 0.05
v_v = np.abs(rng.standard_normal(n_vec).astype(np.float32)) * 0.01
p_b, g_b, m_b, v_b = pad_f32(p_v), pad_f32(g_v), pad_f32(m_v), pad_f32(v_v)
lr, b1, b2, wd, eps, bc1, bc2 = 1e-3, 0.9, 0.999, 0.01, 1e-8, 0.1, 0.001
assert adamw(fptr(p_b), fptr(g_b), fptr(m_b), fptr(v_b), lr, b1, b2, wd, eps, bc1, bc2, n_vec) == 0
m_ref = b1 * m_v.astype(np.float64) + (1 - b1) * g_v.astype(np.float64)
v_ref = b2 * v_v.astype(np.float64) + (1 - b2) * (g_v.astype(np.float64) ** 2)
p_ref = p_v.astype(np.float64) * (1 - lr * wd) - lr * (m_ref / bc1) / (np.sqrt(v_ref / bc2) + eps)
err_adam = float(np.max(np.abs(p_b[:n_vec] - p_ref)))
assert err_adam < 1e-5
print(f"  adamw_step (n={n_vec}, Newton sqrt): max_err={err_adam:.2e} PASS")

# 2T x 2T causal mask exhaustive check (T=16, 1024 pairs)
T = 16
mask_checks = 0
for q in range(2 * T):
    for k in range(2 * T):
        got = check_2t(q, k, T)
        if q < T:
            exp = 1 if (k < T and k <= q) else 0
        else:
            t = q - T
            exp = 1 if ((k < T and k < t) or k == q) else 0
        assert got == exp, f"mask mismatch at ({q},{k}): {got} vs {exp}"
        mask_checks += 1
assert check_2t(0, 0, 0) == -1 and check_2t(2 * T, 0, T) == -1
print(f"  check_2t_mask: {mask_checks}/1024 exhaustive pairs + invalid guards PASS")

# Budget check (K=4, 16, 32, p=1, 2)
stats = np.zeros(4, dtype=np.uint64)
assert budget_check(32, 1, 2, 1000000, stats.ctypes.data_as(U64P)) == 0
assert stats.tolist() == [32000000, 1000000, 31000000, 1]
assert budget_check(32, 2, 16, 1000000, stats.ctypes.data_as(U64P)) == 0
assert stats.tolist() == [32000000, 1000000, 31000000, 0]  # 2*16 = 32 is NOT < 32
assert budget_check(1, 1, 1, 1000, stats.ctypes.data_as(U64P)) == -1
print("  budget_check (K=32, p=1/2, break-even boundary): PASS")

receipt["tests"]["numerical_parity"] = {
    "gemm_fwd_max_err": err_fwd,
    "gemm_fwd_accum_max_err": err_fwd_acc,
    "gemm_bwd_dx_max_err": err_dx,
    "gemm_bwd_dw_max_err": err_dw,
    "edm_euler_max_err": err_euler,
    "snr_mse_loss_err": err_loss,
    "snr_mse_grad_err": err_gp,
    "adamw_max_err": err_adam,
    "mask_2t_exhaustive_pairs": mask_checks,
}

# =============================================================================
# 2. Finite-Difference Gradient Check & Live 50-Step Training Loop (D=32)
#    2-layer linear residual denoiser: y = (X @ W1) @ W2, trained with snr_mse + adamw
# =============================================================================
print("\n=== 2. Finite-Difference Gradient Check & Live 50-Step Training ===")
Tm, Dm, Hm = 16, 32, 32
X0 = rng.standard_normal((Tm, Dm)).astype(np.float32) * 0.5
Y_tgt = (X0 @ (rng.standard_normal((Dm, Dm)).astype(np.float32) * 0.3)).astype(np.float32)
W1 = rng.standard_normal((Dm, Hm)).astype(np.float32) * 0.25
W2 = rng.standard_normal((Hm, Dm)).astype(np.float32) * 0.25

def fwd_loss_and_grads(X_arr, W1_arr, W2_arr):
    Xb, W1b, W2b = pad_f32(X_arr), pad_f32(W1_arr), pad_f32(W2_arr)
    Hb, Yb, Ytb = pad_f32(np.zeros((Tm, Hm))), pad_f32(np.zeros((Tm, Dm))), pad_f32(Y_tgt)
    dYb, dHb = pad_f32(np.zeros((Tm, Dm))), pad_f32(np.zeros((Tm, Hm)))
    dW2b, dW1b, dXb = pad_f32(np.zeros((Hm, Dm))), pad_f32(np.zeros((Dm, Hm))), pad_f32(np.zeros((Tm, Dm)))
    ol = np.zeros(4, dtype=np.float32)
    assert gemm_fwd(fptr(Xb), fptr(W1b), fptr(Hb), Tm, Dm, Hm, 0) == 0
    assert gemm_fwd(fptr(Hb), fptr(W2b), fptr(Yb), Tm, Hm, Dm, 0) == 0
    assert snr_mse(fptr(Yb), fptr(Ytb), fptr(dYb), fptr(ol), 1.0, 0.5, Tm * Dm) == 0
    assert gemm_bwd_dw(fptr(Hb), fptr(dYb), fptr(dW2b), Tm, Hm, Dm, 0) == 0
    assert gemm_bwd_dx(fptr(dYb), fptr(W2b), fptr(dHb), Tm, Hm, Dm, 0) == 0
    assert gemm_bwd_dw(fptr(Xb), fptr(dHb), fptr(dW1b), Tm, Dm, Hm, 0) == 0
    assert gemm_bwd_dx(fptr(dHb), fptr(W1b), fptr(dXb), Tm, Dm, Hm, 0) == 0
    return float(ol[0]), dXb[:Tm*Dm].reshape(Tm, Dm).copy(), dW1b[:Dm*Hm].reshape(Dm, Hm).copy(), dW2b[:Hm*Dm].reshape(Hm, Dm).copy()

loss0, gX, gW1, gW2 = fwd_loss_and_grads(X0, W1, W2)
eps_fd = 2.5e-3
cos_results = {}
for name, arr, grad in [("X", X0, gX), ("W1", W1, gW1), ("W2", W2, gW2)]:
    fd = np.zeros_like(arr)
    idxs = rng.choice(arr.size, size=min(64, arr.size), replace=False)
    a_vals, f_vals = [], []
    for idx in idxs:
        ap = arr.copy(); ap.ravel()[idx] += eps_fd
        am = arr.copy(); am.ravel()[idx] -= eps_fd
        if name == "X":
            lp, _, _, _ = fwd_loss_and_grads(ap, W1, W2)
            lm, _, _, _ = fwd_loss_and_grads(am, W1, W2)
        elif name == "W1":
            lp, _, _, _ = fwd_loss_and_grads(X0, ap, W2)
            lm, _, _, _ = fwd_loss_and_grads(X0, am, W2)
        else:
            lp, _, _, _ = fwd_loss_and_grads(X0, W1, ap)
            lm, _, _, _ = fwd_loss_and_grads(X0, W1, am)
        a_vals.append(float(grad.ravel()[idx]))
        f_vals.append((lp - lm) / (2 * eps_fd))
    av, fv = np.array(a_vals), np.array(f_vals)
    cos = float(np.dot(av, fv) / (np.linalg.norm(av) * np.linalg.norm(fv) + 1e-12))
    rel = float(np.linalg.norm(av - fv) / (np.linalg.norm(fv) + 1e-12))
    cos_results[name] = {"cosine": cos, "rel_l2": rel}
    assert cos >= 0.99995, f"FD mismatch for {name}: cos={cos}"
    print(f"  FD grad check {name}: cosine={cos:.8f}, rel_l2={rel:.2e} PASS")

# Live 50-step AdamW training using ONLY dblock_engine_proved.so
W1_t, W2_t = pad_f32(W1), pad_f32(W2)
m1, v1 = pad_f32(np.zeros((Dm, Hm))), pad_f32(np.zeros((Dm, Hm)))
m2, v2 = pad_f32(np.zeros((Hm, Dm))), pad_f32(np.zeros((Hm, Dm)))
losses = []
for step in range(1, 51):
    loss_s, _, g1, g2 = fwd_loss_and_grads(X0, W1_t[:Dm*Hm].reshape(Dm, Hm), W2_t[:Hm*Dm].reshape(Hm, Dm))
    losses.append(loss_s)
    bc1_s = 1.0 - (0.9 ** step)
    bc2_s = 1.0 - (0.999 ** step)
    g1b, g2b = pad_f32(g1), pad_f32(g2)
    assert adamw(fptr(W1_t), fptr(g1b), fptr(m1), fptr(v1), 0.05, 0.9, 0.999, 1e-4, 1e-8, bc1_s, bc2_s, Dm * Hm) == 0
    assert adamw(fptr(W2_t), fptr(g2b), fptr(m2), fptr(v2), 0.05, 0.9, 0.999, 1e-4, 1e-8, bc1_s, bc2_s, Hm * Dm) == 0
assert losses[-1] < losses[0] * 0.05
print(f"  50-step AdamW training via proved .so: loss {losses[0]:.6f} -> {losses[-1]:.6f} ({losses[0]/losses[-1]:.1f}x reduction) PASS")
receipt["tests"]["fd_grad_check"] = cos_results
receipt["tests"]["training_50_steps"] = {"loss_start": losses[0], "loss_end": losses[-1]}

# =============================================================================
# 3. Defensive Malformed / NaN / Inf / OOB Rejection Tests (Zero crashes!)
# =============================================================================
print("\n=== 3. Defensive Malformed / NaN / Inf / OOB Input Tests ===")
nan_buf = pad_f32(np.array([float("nan"), 1.0], dtype=np.float32))
inf_buf = pad_f32(np.array([float("inf"), 1.0], dtype=np.float32))
ok_buf = pad_f32(np.ones(16, dtype=np.float32))
out_z = pad_f32(np.zeros(16, dtype=np.float32))
assert gemm_fwd(fptr(ok_buf), fptr(ok_buf), fptr(out_z), 0, 4, 4, 0) == -1
assert gemm_fwd(fptr(ok_buf), fptr(ok_buf), fptr(out_z), 129, 4, 4, 0) == -1
assert gemm_fwd(fptr(nan_buf), fptr(ok_buf), fptr(out_z), 2, 2, 2, 0) == -2
assert gemm_fwd(fptr(inf_buf), fptr(ok_buf), fptr(out_z), 2, 2, 2, 0) == -2
assert edm_euler(fptr(ok_buf), fptr(ok_buf), fptr(out_z), 1.0, 1.5, 4) == -1  # ascending schedule rejected!
assert edm_euler(fptr(ok_buf), fptr(ok_buf), fptr(out_z), 0.0, 0.0, 4) == -1  # zero sigma_cur rejected!
assert edm_euler(fptr(ok_buf), fptr(ok_buf), fptr(out_z), 1.0, 0.5, 16385) == -1  # n > CAP rejected!
assert edm_euler(fptr(nan_buf), fptr(ok_buf), fptr(out_z), 1.0, 0.5, 2) == -2
assert snr_mse(fptr(ok_buf), fptr(ok_buf), fptr(out_z), fptr(out_loss), -1.0, 0.5, 4) == -1
assert snr_mse(fptr(ok_buf), fptr(ok_buf), fptr(out_z), fptr(out_loss), 1.0, 0.0, 4) == -1
assert adamw(fptr(out_z), fptr(ok_buf), fptr(out_z), fptr(out_z), 0.01, 1.0, 0.99, 0.0, 1e-8, 0.1, 0.1, 4) == -1
assert adamw(fptr(out_z), fptr(nan_buf), fptr(out_z), fptr(out_z), 0.01, 0.9, 0.99, 0.0, 1e-8, 0.1, 0.1, 2) == -2
print("  12/12 malformed / NaN / Inf / OOB calls safely returned -1/-2 with zero crash PASS")
receipt["tests"]["defensive_rejections"] = 12

# =============================================================================
# 4. Fail-Closed Compiler & Proof Negative Mutants (ALL 5 MUST FAIL!)
# =============================================================================
print("\n=== 4. Fail-Closed Compiler & Proof Negative Mutants (ALL 5 MUST BE REJECTED) ===")
MUT_DIR = WORK / "mutants"
MUT_DIR.mkdir(exist_ok=True)
orig_rt = (WORK / "dblock_engine_proved.rt").read_text()

# 4a. Compiler verdict soundness mutants: bodies trivially pass theorem + typing,
#     and MUST be fail-closed REJECTED at `rattle-cdylib verdict` with ZERO .so emitted!
verdict_mutants = {
    "m1_compiler_export_requires": (
        """#![dialect(Rattle)]
#![targets("x86_64-linux")]

#[unsafe(no_mangle)]
pub extern "C" fn bad_export_with_requires(a: u64) -> u64
    requires { a < 100 }
{
    a
}
pub fn main() {}
""",
        "foreign code may call it",
    ),
    "m2_compiler_export_unsafe": (
        """#![dialect(Rattle)]
#![targets("x86_64-linux")]

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bad_unsafe_export(a: u64) -> u64 {
    a
}
pub fn main() {}
""",
        "foreign code may call it",
    ),
}

for name, (src_text, expected_substr) in verdict_mutants.items():
    m_rt = MUT_DIR / f"{name}.rt"
    m_rt.write_text(src_text)
    m_thm = MUT_DIR / f"{name}.theorem"
    m_typ = MUT_DIR / f"{name}.typing"
    m_rtb = MUT_DIR / f"{name}.rtb"
    m_rto = MUT_DIR / f"{name}.rto"
    m_imp = MUT_DIR / f"{name}_imp.o"
    m_base = MUT_DIR / f"{name}_base.so"
    m_so = MUT_DIR / f"{name}.so"
    for cmd, lbl in [
        ([R, "theorem", "--threads", "1", "--crate-name", name, "--library-crates", "core",
          "--interface", str(WORK / "core.rti"), "--contracts", str(WORK / "core.contracts"),
          *logic_args, "--output", str(m_thm), str(m_rt)], "theorem"),
        ([R, "typing", "--threads", "1", "--crate-name", name, "--library-crates", "core",
          "--interface", str(WORK / "core.rti"), "--contracts", str(WORK / "core.contracts"),
          *logic_args, "--output", str(m_typ), str(m_thm)], "typing"),
        ([R, "bodies", "--threads", "1", "--crate-name", name, "--library-crates", "core",
          "--interface", str(WORK / "core.rti"), "--codegen-interface", str(WORK / "core.rtc"),
          "--output", str(m_rtb), str(m_rt)], "bodies"),
        ([R, "object", "-O3", "--no-fallback", "--threads", "1", "--crate-name", name, "--library-crates", "core",
          "--output", str(m_rto), str(m_rtb)], "object"),
        ([R, "imports", "--library", "--crate-name", name, "--output", str(m_imp),
          str(WORK / "core.rto"), str(m_rto)], "imports"),
        (["cc", "-shared", "-Wl,-z,nodelete", str(m_imp), "-pthread", "-o", str(m_base)], "cc"),
    ]:
        pr = subprocess.run(cmd, text=True, capture_output=True)
        assert pr.returncode == 0, f"{name} setup {lbl} failed: {pr.stdout}\n{pr.stderr}"
    pv = subprocess.run(
        [R, "verdict", "-O3", "--no-fallback", "--threads", "1", "--crate-name", name, "--library-crates", "core",
         *logic_args, "--image", str(m_base), "--output", str(m_so),
         str(WORK / "core.theorem"), str(m_thm)],
        text=True, capture_output=True,
    )
    combined = (pv.stdout + "\n" + pv.stderr).strip()
    assert pv.returncode != 0, f"VERDICT MUTANT {name} UNEXPECTEDLY PASSED!"
    assert not m_so.exists(), f"VERDICT MUTANT {name} emitted a .so!"
    assert expected_substr in combined, f"VERDICT MUTANT {name} missing {expected_substr!r} in:\n{combined[:500]}"
    first_err = next((l for l in combined.splitlines() if "error:" in l), combined.splitlines()[0])
    print(f"  REJECTED_AT_VERDICT_OK {name} (rc={pv.returncode}): {first_err[:120]}")
    receipt["mutants"][name] = {
        "stage": "verdict",
        "rc": pv.returncode,
        "first_error": first_err[:200],
        "so_emitted": False,
    }

# 4b. Proof soundness mutants: MUST be rejected at `rattle-cdylib theorem` with ZERO .theorem emitted!
mutants = {
    # Proof bounds mutant 3: relax `m > 128` -> `m > 129` in gemm_fwd (potential OOB!)
    "m3_proof_oob_dim": (
        orig_rt.replace(
            "if m == 0 || k == 0 || n == 0 || m > 128 || k > 128 || n > 128 {",
            "if m == 0 || k == 0 || n == 0 || m > 129 || k > 128 || n > 128 {",
            1,
        ),
        True,
        "",
    ),
    # Proof contract mutant 4: leak clean target token t to noisy query T+t (`k_pos < t` -> `k_pos <= t`)
    "m4_proof_mask_leak": (
        orig_rt.replace(
            "if (k_pos < seq_len && k_pos < t) || k_pos == q_pos {",
            "if (k_pos < seq_len && k_pos <= t) || k_pos == q_pos {",
            1,
        ),
        True,
        "",
    ),
    # Proof IEEE-754 NaN mutant 5: remove `if !is_fin(av) || !is_fin(bv)` before `fmul(av, bv)`
    "m5_proof_nan_unguarded": (
        orig_rt.replace(
            "                if !is_fin(av) || !is_fin(bv) {\n                    return -2;\n                }\n                acc = fadd(acc, fmul(av, bv));",
            "                acc = fadd(acc, fmul(av, bv));",
            1,
        ),
        True,
        "",
    ),
}

for name, (src_text, use_full_proofs, expected_substr) in mutants.items():
    m_rt = MUT_DIR / f"{name}.rt"
    m_rt.write_text(src_text)
    m_thm = MUT_DIR / f"{name}.theorem"
    cmd = [
        R, "theorem", "--threads", "1",
        "--crate-name", "dblock_engine_proved" if use_full_proofs else name,
        "--library-crates", "core",
        "--interface", str(WORK / "core.rti"),
        "--contracts", str(WORK / "core.contracts"),
        *logic_args,
        "--output", str(m_thm),
    ]
    if use_full_proofs:
        cmd += [
            "--antt", f"Invariants.antt={WORK / 'Invariants.antt'}",
            "--antt", f"DiffusionBlocksBounds.antt={WORK / 'DiffusionBlocksBounds.antt'}",
            "--antt", f"Lib.antt={WORK / 'Lib.antt'}",
        ]
    cmd.append(str(m_rt))
    p = subprocess.run(cmd, text=True, capture_output=True)
    combined = (p.stdout + "\n" + p.stderr).strip()
    assert p.returncode != 0, f"MUTANT {name} UNEXPECTEDLY PASSED!"
    assert not m_thm.exists(), f"MUTANT {name} wrote a .theorem file!"
    if expected_substr:
        assert expected_substr in combined, f"MUTANT {name} missing '{expected_substr}' in:\n{combined[:400]}"
    first_err = next((l for l in combined.splitlines() if "error:" in l), combined.splitlines()[0] if combined else "")
    print(f"  REJECTED_OK {name} (rc={p.returncode}): {first_err[:110]}")
    receipt["mutants"][name] = {"rc": p.returncode, "first_error": first_err[:180], "theorem_emitted": False}

# =============================================================================
# 5. Standalone Executable Verdict Zero-Regression Test
# =============================================================================
print("\n=== 5. Standalone Executable Verdict Zero-Regression Test ===")
REG_DIR = WORK / "reg_standalone"
REG_DIR.mkdir(exist_ok=True)
(REG_DIR / "app.rt").write_text("""#![dialect(Rattle)]
#![targets("x86_64-linux")]

#[total]
fn add_checked(a: u64, b: u64) -> u64
    requires { a < 1000 × b < 1000 }
    ensures { result ≡ a + b }
{
    a + b
}

pub fn main() {
    let s = add_checked(21, 21);
    if s != 42 {
        loop {}
    }
}
""")
(REG_DIR / "Lib.antt").write_text("""from RattleGenerated.Prelude use ThisTarget
mod proofs ⦃this_target : ThisTarget⦄ where
from Rattle.reg_app.crate.needs use
    add_checked-overflow_add-result-goal,
    add_checked-returns-goal,
    main-add_checked-s-requires-goal

pub add_checked-overflow_add-result {𝓁} : add_checked-overflow_add-result-goal {𝓁}
add_checked-overflow_add-result known = grind_qf

pub add_checked-returns {𝓁} : add_checked-returns-goal {𝓁}
add_checked-returns known = grind_qf

pub main-add_checked-s-requires {𝓁} : main-add_checked-s-requires-goal {𝓁}
main-add_checked-s-requires known = grind_qf
""")

for cmd, lbl in [
    ([R, "theorem", "--threads", "1", "--crate-name", "reg_app", "--library-crates", "core",
      "--interface", str(WORK / "core.rti"), "--contracts", str(WORK / "core.contracts"),
      "--antt", f"Lib.antt={REG_DIR / 'Lib.antt'}", *logic_args,
      "--output", str(REG_DIR / "reg_app.theorem"), str(REG_DIR / "app.rt")], "reg theorem"),
    ([R, "typing", "--threads", "1", "--crate-name", "reg_app", "--library-crates", "core",
      "--interface", str(WORK / "core.rti"), "--contracts", str(WORK / "core.contracts"),
      *logic_args, "--output", str(REG_DIR / "reg_app.typing"), str(REG_DIR / "reg_app.theorem")], "reg typing"),
    ([R, "verdict", "-O3", "--no-fallback", "--threads", "1", "--crate-name", "reg_app", "--library-crates", "core",
      *logic_args, "--output", str(REG_DIR / "reg_app.elf"),
      str(WORK / "core.theorem"), str(REG_DIR / "reg_app.theorem")], "reg standalone verdict"),
]:
    p = subprocess.run(cmd, text=True, capture_output=True)
    if p.returncode != 0:
        raise SystemExit(f"REGRESSION FAILED {lbl}:\n{p.stdout}\n{p.stderr}")

p_run = subprocess.run([str(REG_DIR / "reg_app.elf")], timeout=5)
assert p_run.returncode == 0
print(f"  standalone verdict ELF executed cleanly (rc={p_run.returncode}, size={(REG_DIR / 'reg_app.elf').stat().st_size}B) PASS")
receipt["tests"]["standalone_verdict_regression"] = {
    "elf_rc": p_run.returncode,
    "elf_size_bytes": (REG_DIR / "reg_app.elf").stat().st_size,
}

(WORK / "VERIFICATION_RECEIPT.json").write_text(json.dumps(receipt, indent=2))
print("\nALL_LIVE_CTYPES_FD_MUTANTS_AND_REGRESSION_PASSED!!!")
