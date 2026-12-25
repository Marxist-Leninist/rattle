"""Physical Turing sm_75 GPU Qualification Suite for Rattle PTX v2 Kernels.
Verifies:
  1. ptxas -arch=sm_75 assembly cleanly succeeds.
  2. All 12 Rattle-emitted PTX kernels match CPU FP64 reference.
  3. db_gpu_fwd / db_gpu_dx / db_gpu_dw actual max error stays strictly inside the
     Rattle-proved Higham FP32 bound: |fl(a.b) - a.b| <= 2 * n * 2^-24 * sum(|a_k||b_k|).
  4. Hardware bounds guards reject invalid Euler ascending steps (t > s).
  5. db_gpu_stable_edm_weight caps 250,004x small-sigma spikes & sanitizes NaN/Inf.
  6. db_gpu_finite_norm_sq catches injected NaN, +Inf, -Inf, and square-overflow (1e25).
  7. db_gpu_scale_clamp bounds & sanitizes nonfinite values.
  8. db_gpu_scaled_log_softmax + db_gpu_mix_logprobs match CPU FP64 & obey Jensen NLL dominance.
"""
import hashlib
import json
import math
import pathlib
import subprocess
import torch
import native_v2 as native

torch.manual_seed(20261225)
torch.backends.cuda.matmul.allow_tf32 = False
U_FP32 = 2.0 ** -24

ptx_path = pathlib.Path("db_kernels_v2.ptx")
ptx_bytes = ptx_path.read_bytes()
ptx_sha = hashlib.sha256(ptx_bytes).hexdigest()

# 1. Real ptxas -arch=sm_75 assembly verification
res = subprocess.run(
    ["ptxas", "-arch=sm_75", "-v", str(ptx_path), "-o", "db_kernels_v2.cubin"],
    capture_output=True,
    text=True,
    check=True,
)
cubin_sha = hashlib.sha256(pathlib.Path("db_kernels_v2.cubin").read_bytes()).hexdigest()

native.load(str(ptx_path))
report = {
    "gpu": torch.cuda.get_device_name(0),
    "sm": list(torch.cuda.get_device_capability(0)),
    "ptx_sha256": ptx_sha,
    "ptx_bytes": len(ptx_bytes),
    "cubin_sha256": cubin_sha,
    "ptxas_stderr_lines": len(res.stderr.strip().splitlines()),
    "checks": {},
}

# 2. db_gpu_fwd / db_gpu_dx / db_gpu_dw parity + Higham Rattle-proved bound verification
max_ratio_to_higham = 0.0
max_abs_matmul = 0.0
for (r, di, do) in [(64, 32, 96), (64, 32, 256), (128, 64, 32), (256, 128, 64)]:
    x = torch.randn(r, di, device="cuda", dtype=torch.float32) * 3.0
    w = torch.randn(do, di, device="cuda", dtype=torch.float32) * 0.5
    g = torch.randn(r, do, device="cuda", dtype=torch.float32) * 1.5
    x_req = x.clone().detach().requires_grad_(True)
    w_req = w.clone().detach().requires_grad_(True)
    y_gpu = native.RLinearFn.apply(x_req, w_req)
    y_gpu.backward(g)
    torch.cuda.synchronize()

    # Exact FP64 CPU reference + exact Higham bound 2 * n * u * (|A| @ |B|)
    xd, wd, gd = x.cpu().double(), w.cpu().double(), g.cpu().double()
    y_ref = xd @ wd.t()
    y_abs_dot = xd.abs() @ wd.abs().t()
    higham_fwd = 2.0 * di * U_FP32 * y_abs_dot
    err_fwd = (y_gpu.detach().cpu().double() - y_ref).abs()
    assert torch.all(err_fwd <= higham_fwd + 1e-12), "fwd exceeded Higham bound!"
    ratio_fwd = float((err_fwd / higham_fwd.clamp(min=1e-12)).max())

    dx_ref = gd @ wd
    higham_dx = 2.0 * do * U_FP32 * (gd.abs() @ wd.abs())
    err_dx = (x_req.grad.cpu().double() - dx_ref).abs()
    assert torch.all(err_dx <= higham_dx + 1e-12), "dx exceeded Higham bound!"
    ratio_dx = float((err_dx / higham_dx.clamp(min=1e-12)).max())

    dw_ref = gd.t() @ xd
    higham_dw = 2.0 * r * U_FP32 * (gd.abs().t() @ xd.abs())
    err_dw = (w_req.grad.cpu().double() - dw_ref).abs()
    assert torch.all(err_dw <= higham_dw + 1e-12), "dw exceeded Higham bound!"
    ratio_dw = float((err_dw / higham_dw.clamp(min=1e-12)).max())

    max_ratio_to_higham = max(max_ratio_to_higham, ratio_fwd, ratio_dx, ratio_dw)
    max_abs_matmul = max(max_abs_matmul, float(err_fwd.max()), float(err_dx.max()), float(err_dw.max()))

report["checks"]["matmul_fwd_dx_dw_higham"] = {
    "passed": True,
    "max_abs_err_vs_fp64": max_abs_matmul,
    "max_ratio_to_rattle_higham_bound": max_ratio_to_higham,
    "strictly_below_1": max_ratio_to_higham < 1.0,
}

# 3. Blend forward + backward + Euler descending non-expansiveness + ascending rejection
a = torch.randn(4, 32, 32, device="cuda", requires_grad=True)
b = torch.randn(4, 32, 32, device="cuda", requires_grad=True)
wa = torch.tensor([0.2, 0.5, 0.8, 0.99], device="cuda")
wb = torch.tensor([0.8, 0.5, 0.2, 0.01], device="cuda")
z_gpu = native.blend(a, b, wa, wb)
g_b = torch.randn_like(z_gpu)
z_gpu.backward(g_b)
z_ref = wa.view(-1, 1, 1).double() * a.detach().double() + wb.view(-1, 1, 1).double() * b.detach().double()
blend_err = float((z_gpu.detach().cpu().double() - z_ref.cpu()).abs().max())
ga_err = float((a.grad.cpu().double() - (wa.view(-1, 1, 1).double() * g_b.double()).cpu()).abs().max())
gb_err = float((b.grad.cpu().double() - (wb.view(-1, 1, 1).double() * g_b.double()).cpu()).abs().max())
assert blend_err < 1e-5 and ga_err < 1e-5 and gb_err < 1e-5

ez = torch.randn(2, 32, 32, device="cuda") * 10.0
ed = torch.randn(2, 32, 32, device="cuda") * 10.0
eo = native.euler(ez, ed, 10.0, 2.5)
eo_ref = 0.25 * ez.cpu().double() + 0.75 * ed.cpu().double()
euler_err = float((eo.cpu().double() - eo_ref).abs().max())
bound_m = torch.maximum(ez.abs(), ed.abs())
assert torch.all(eo.abs() <= bound_m + 1e-5), "Euler non-expansive violated!"
# Hardware ascending-step rejection test (bypass Python check, invoke raw PTX with t > s):
sentinel = torch.full_like(ez, -777.0)
native.launch("db_gpu_euler", ez.numel(), [native.ptr(ez), native.ptr(ed), native.ptr(sentinel), native.u(ez.numel()), native.f(2.5), native.f(10.0)])
torch.cuda.synchronize()
assert torch.all(sentinel == -777.0), "PTX hardware guard failed to reject ascending Euler t > s!"
report["checks"]["blend_and_euler"] = {
    "passed": True,
    "blend_max_err": blend_err,
    "blend_bwd_max_err": max(ga_err, gb_err),
    "euler_max_err": euler_err,
    "euler_nonexpansive_ok": True,
    "ptx_ascending_euler_rejected": True,
}

# 4. db_gpu_mask exact parity
for t in (16, 32, 64):
    mg = native.mask(t).cpu()
    mr = torch.zeros((2 * t, 2 * t), dtype=torch.bool)
    for r in range(2 * t):
        for c in range(2 * t):
            if r < t:
                mr[r, c] = (c <= r)
            else:
                mr[r, c] = (r == c) or (c < t and c + t <= r)
    assert torch.equal(mg, mr), f"mask mismatch for T={t}"
report["checks"]["mask_exact"] = {"passed": True, "tested_T": [16, 32, 64]}

# 5. db_gpu_stable_edm_weight: caps 250,004x small-sigma spikes & sanitizes NaN/Inf/neg
sigmas = torch.tensor([0.002, 0.01, 0.1, 0.5, 1.0, 10.0, 80.0, float("nan"), float("inf"), -2.0], device="cuda")
w_gpu = native.stable_edm_weight(sigmas, w_cap=16.0, sigma_data_sq=0.25).cpu()
assert torch.all(torch.isfinite(w_gpu)), "stable_edm_weight emitted nonfinite!"
assert torch.all(w_gpu <= 16.0 + 1e-6) and torch.all(w_gpu >= 4.0 - 1e-5), f"weights out of [4,16]: {w_gpu}"
# Check exact values on valid entries
expected_w = [min(4.0 + 1.0 / (s * s), 16.0) for s in [0.002, 0.01, 0.1, 0.5, 1.0, 10.0, 80.0]] + [16.0, 16.0, 16.0]
w_err = float((w_gpu.double() - torch.tensor(expected_w, dtype=torch.float64)).abs().max())
assert w_err < 1e-5, f"stable_edm_weight err {w_err}"
report["checks"]["stable_edm_weight"] = {
    "passed": True,
    "raw_weight_at_0p002": 4.0 + 1.0 / (0.002 ** 2),
    "capped_weight_at_0p002": float(w_gpu[0]),
    "nan_inf_neg_sanitized_to_cap": True,
    "max_err": w_err,
}

# 6. db_gpu_finite_norm_sq: normal L2 match + catches NaN, +Inf, -Inf, and square overflow (1e25)
t_ok = torch.randn(4096, device="cuda")
nsq, bad = native.finite_norm_sq([t_ok])
ref_nsq = float((t_ok.cpu().double() ** 2).sum())
assert bad == 0 and abs(nsq - ref_nsq) / ref_nsq < 1e-5
t_bad = torch.tensor([1.0, float("nan"), 2.0, float("inf"), float("-inf"), 1e25, 3.0], device="cuda")
nsq_b, bad_b = native.finite_norm_sq([t_bad])
assert bad_b == 4 and abs(nsq_b - 14.0) < 1e-4, f"expected bad=4, sum=14 got bad={bad_b}, sum={nsq_b}"
report["checks"]["finite_norm_sq"] = {
    "passed": True,
    "clean_rel_err": abs(nsq - ref_nsq) / ref_nsq,
    "injected_bad_caught": bad_b,
    "clean_entries_sum_preserved": nsq_b,
}

# 7. db_gpu_scale_clamp: bounded clamp + NaN/Inf zeroing
tc = torch.tensor([-100.0, -2.0, 0.5, 50.0, float("nan"), float("inf")], device="cuda")
native.scale_clamp_(tc, scale=0.5, max_abs=5.0)
tc_cpu = tc.cpu().tolist()
assert tc_cpu == [-5.0, -1.0, 0.25, 5.0, 0.0, 0.0], f"scale_clamp got {tc_cpu}"
report["checks"]["scale_clamp"] = {"passed": True, "output": tc_cpu}

# 8. db_gpu_scaled_log_softmax + db_gpu_mix_logprobs + Jensen dominance
M, B_t, T_t, V = 16, 2, 32, 256
logits_m = torch.randn(M, B_t, T_t, V, device="cuda") * 4.0
# Include extreme logits to prove overflow/underflow immunity
logits_m[0, 0, 0, 5] = 400.0
logits_m[0, 0, 0, 6] = -400.0
tau = 1.75
lp_gpu = native.scaled_log_softmax(logits_m, tau=tau)
mix_gpu = native.mix_logprobs(lp_gpu)
torch.cuda.synchronize()
lp_ref = torch.log_softmax(logits_m.cpu().double() / tau, dim=-1)
mix_ref = torch.logsumexp(lp_ref, dim=0) - math.log(M)
lsm_err = float((lp_gpu.cpu().double() - lp_ref).abs().max())
normal_lsm_err = float((lp_gpu[1:].cpu().double() - lp_ref[1:]).abs().max())
mix_err = float((mix_gpu.cpu().double() - mix_ref).abs().max())
simplex_err = float((mix_gpu.cpu().double().exp().sum(dim=-1) - 1.0).abs().max())
# Jensen inequality check on random targets: NLL(mix) <= mean_m NLL(draw_m)
targets = torch.randint(0, V, (B_t, T_t))
nll_mix = float(-mix_gpu.cpu().double().gather(-1, targets[..., None]).mean())
nll_mean_single = float(-lp_gpu.cpu().double().gather(-1, targets[None, ..., None].expand(M, -1, -1, -1)).mean())
assert normal_lsm_err < 5e-6 and lsm_err < 4.0 * (800.0 / tau) * U_FP32
assert mix_err < 5e-6 and simplex_err < 1e-6
assert nll_mix <= nll_mean_single + 1e-6, "Jensen violated!"
report["checks"]["scaled_log_softmax_and_mixture"] = {
    "passed": True,
    "normal_log_softmax_max_err_vs_fp64": normal_lsm_err,
    "extreme_400_log_softmax_max_err_vs_fp64": lsm_err,
    "mix_logprobs_max_err_vs_fp64": mix_err,
    "simplex_sum_max_err": simplex_err,
    "jensen_mean_single_nll": nll_mean_single,
    "jensen_mixture_nll": nll_mix,
    "jensen_gain_nats": nll_mean_single - nll_mix,
}

pathlib.Path("qualify_v2_report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
print(json.dumps(report, indent=2, sort_keys=True))
print("ALL_12_RATTLE_PTX_V2_KERNELS_QUALIFIED_OK")
