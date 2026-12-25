#!/usr/bin/env python3
"""
Step 3: Live physical Turing sm_75 (GTX 1660 SUPER) hardware verification of ALL 8
direct-SASS 2,984-byte .cubin kernels emitted IN MEMORY by the zero-`--unproved`
`rattle_dblock_unified_proved.so`, plus live GPU<->CPU proved-Rattle parity on
Sakana §5.4 MC Log-Sum-Exp Mixture NLL.
"""
import ctypes, hashlib, json, math, pathlib, time
import numpy as np
import torch

SO_PATH = pathlib.Path("/tmp/rattle_nll_solver/rattle_dblock_unified_proved.so")
OUT_JSON = pathlib.Path("/tmp/rattle_nll_solver/gpu_8cubins_verify.json")

KERNEL_SPECS = [
    (0, "rgpu_axpby_f32",      "a*x + b*z"),
    (1, "rgpu_mul_add_f32",    "a*(x*z + b)"),
    (2, "rgpu_relu_axpby_f32", "max(0, a*x + b*z)"),
    (3, "rgpu_sqdiff_f32",     "a*(x - z)^2 + b"),
    (4, "rgpu_exp2_shift_f32", "exp2(a*(x - z) + b) [MUFU.EX2]"),
    (5, "rgpu_log2_nll_f32",   "a*log2(x + b) + z [MUFU.LG2]"),
    (6, "rgpu_euler_heun_f32", "x + a*(x - z) + b [EDM Euler/Heun]"),
    (7, "rgpu_rcp_scale_f32",  "(a*x) / (z + b) [MUFU.RCP]"),
]


class UnifiedRattleGpuDriver:
    def __init__(self, so_path: pathlib.Path):
        self.rlib = ctypes.CDLL(str(so_path))
        U8P = ctypes.POINTER(ctypes.c_uint8)
        FP = ctypes.POINTER(ctypes.c_float)
        U64P = ctypes.POINTER(ctypes.c_uint64)

        self.c_emit = self.rlib.rattle_emit_sm75_cubin
        self.c_emit.argtypes = [ctypes.c_uint64, U8P]
        self.c_emit.restype = ctypes.c_uint64

        self.c_launch = self.rlib.rattle_gpu_launch_allowed
        self.c_launch.argtypes = [ctypes.c_uint64] * 6
        self.c_launch.restype = ctypes.c_int64

        self.c_mcmix = self.rlib.rattle_cpu_mc_mixture_nll_f32
        self.c_mcmix.argtypes = [FP, U64P, FP, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64]
        self.c_mcmix.restype = ctypes.c_int64

        self.libcuda = ctypes.CDLL("libcuda.so.1")
        assert self.libcuda.cuInit(0) == 0
        _ = torch.zeros(1, device="cuda")
        torch.cuda.synchronize()
        self.ctx = ctypes.c_void_p()
        assert self.libcuda.cuCtxGetCurrent(ctypes.byref(self.ctx)) == 0
        assert self.ctx.value is not None

        self.mods = {}
        self.funcs = {}
        self.shas = {}
        self.launches = 0
        self.elements = 0

        buf = np.zeros(2984, dtype=np.uint8)
        for mode, name, _desc in KERNEL_SPECS:
            written = self.c_emit(mode, buf.ctypes.data_as(U8P))
            assert written == 2984, f"mode {mode} returned {written}"
            raw = buf.tobytes()
            self.shas[name] = hashlib.sha256(raw).hexdigest()
            mod = ctypes.c_void_p()
            rc = self.libcuda.cuModuleLoadData(ctypes.byref(mod), ctypes.c_char_p(raw))
            assert rc == 0, f"cuModuleLoadData failed for {name} (mode={mode}): rc={rc}"
            fn = ctypes.c_void_p()
            rc = self.libcuda.cuModuleGetFunction(ctypes.byref(fn), mod, b"rgpu_tensor_f32")
            assert rc == 0, f"cuModuleGetFunction failed for {name}: rc={rc}"
            self.mods[name] = mod
            self.funcs[name] = fn

    def _bind_ctx(self):
        cur = ctypes.c_void_p()
        self.libcuda.cuCtxGetCurrent(ctypes.byref(cur))
        if cur.value != self.ctx.value:
            assert self.libcuda.cuCtxSetCurrent(self.ctx) == 0

    def run_op(self, name: str, x: torch.Tensor, z: torch.Tensor, a: float, b: float, out: torch.Tensor = None, check_guard: bool = True) -> torch.Tensor:
        x_c = x.contiguous()
        z_c = z.contiguous()
        assert x_c.dtype == torch.float32 and z_c.dtype == torch.float32
        assert x_c.numel() == z_c.numel()
        n = x_c.numel()
        if out is None:
            out = torch.empty_like(x_c)
        else:
            assert out.is_contiguous() and out.numel() >= n
        if n == 0:
            return out
        self._bind_ctx()
        threads = 256
        blocks = (n + threads - 1) // threads
        out_ptr = out.data_ptr()
        x_ptr = x_c.data_ptr()
        z_ptr = z_c.data_ptr()
        if check_guard:
            ok = self.c_launch(blocks, threads, n, out_ptr, x_ptr, z_ptr)
            assert ok == 1, f"Rattle proved launch guard rejected ({blocks}, {threads}, {n})"
        p_out = ctypes.c_uint64(out_ptr)
        p_x = ctypes.c_uint64(x_ptr)
        p_z = ctypes.c_uint64(z_ptr)
        p_a = ctypes.c_float(float(a))
        p_b = ctypes.c_float(float(b))
        p_n = ctypes.c_uint32(n)
        params = (ctypes.c_void_p * 6)(
            ctypes.addressof(p_out), ctypes.addressof(p_x), ctypes.addressof(p_z),
            ctypes.addressof(p_a), ctypes.addressof(p_b), ctypes.addressof(p_n),
        )
        stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        rc = self.libcuda.cuLaunchKernel(
            self.funcs[name], blocks, 1, 1, threads, 1, 1, 0, stream, params, None
        )
        assert rc == 0, f"cuLaunchKernel({name}) failed rc={rc}"
        self.launches += 1
        self.elements += n
        return out


def ref_eval(mode: int, x: torch.Tensor, z: torch.Tensor, a: float, b: float) -> torch.Tensor:
    if mode == 0:
        return a * x + b * z
    elif mode == 1:
        return a * (x * z + b)
    elif mode == 2:
        return torch.clamp(a * x + b * z, min=0.0)
    elif mode == 3:
        return a * (x - z) ** 2 + b
    elif mode == 4:
        return torch.exp2(a * (x - z) + b)
    elif mode == 5:
        return a * torch.log2(x + b) + z
    elif mode == 6:
        return x + a * (x - z) + b
    elif mode == 7:
        return (a * x) / (z + b)
    raise ValueError(mode)


def main():
    drv = UnifiedRattleGpuDriver(SO_PATH)
    dev = torch.device("cuda")
    torch.manual_seed(2026)

    report = {
        "gpu_name": torch.cuda.get_device_name(0),
        "so_sha256": hashlib.sha256(SO_PATH.read_bytes()).hexdigest(),
        "kernels": {},
        "gpu_cpu_mc_mixture_parity": {},
    }

    sizes = [1, 31, 33, 255, 257, 4097, 1048576]
    a, b = 0.73125, -0.41875

    for mode, name, desc in KERNEL_SPECS:
        max_abs = 0.0
        max_rel = 0.0
        oob_ok = True
        for n in sizes:
            if mode == 5:
                # log2(x + b): keep x + b > 0.01
                x = torch.empty(n, device=dev, dtype=torch.float32).uniform_(0.05, 50.0)
                z = torch.randn(n, device=dev, dtype=torch.float32)
                aa, bb = -1.0, 0.01
            elif mode == 7:
                # (a*x) / (z + b): keep z + b > 0.1
                x = torch.randn(n, device=dev, dtype=torch.float32)
                z = torch.empty(n, device=dev, dtype=torch.float32).uniform_(0.5, 25.0)
                aa, bb = 1.0, 0.25
            elif mode == 4:
                # exp2(a*(x - z) + b): keep exponent in [-20, 0] like softmax!
                x = torch.empty(n, device=dev, dtype=torch.float32).uniform_(-12.0, 0.0)
                z = torch.empty(n, device=dev, dtype=torch.float32).uniform_(0.0, 2.0)
                aa, bb = 1.44269504, 0.0
            else:
                x = torch.randn(n, device=dev, dtype=torch.float32)
                z = torch.randn(n, device=dev, dtype=torch.float32)
                aa, bb = a, b

            # OOB canary: allocate n+16, fill tail with magic sentinel, pass n to kernel!
            out_full = torch.full((n + 16,), -9999.5, device=dev, dtype=torch.float32)
            out_view = out_full[:n]
            drv.run_op(name, x, z, aa, bb, out=out_view)
            torch.cuda.synchronize()
            if not torch.all(out_full[n:] == -9999.5):
                oob_ok = False
            ref = ref_eval(mode, x, z, aa, bb)
            diff = (out_view - ref).abs()
            cur_abs = float(diff.max().item())
            cur_rel = float((diff / ref.abs().clamp(min=1e-6)).max().item())
            max_abs = max(max_abs, cur_abs)
            max_rel = max(max_rel, cur_rel)

        # Bandwidth test on 1M FP32 elements (12 MB read+write per launch x 200 iters)
        n_bw = 1048576
        xb = torch.empty(n_bw, device=dev, dtype=torch.float32).uniform_(0.5, 5.0)
        zb = torch.empty(n_bw, device=dev, dtype=torch.float32).uniform_(0.5, 5.0)
        ob = torch.empty(n_bw, device=dev, dtype=torch.float32)
        aa_b, bb_b = (1.44269504, 0.0) if mode == 4 else ((-1.0, 0.01) if mode == 5 else (a, b))
        for _ in range(10):
            drv.run_op(name, xb, zb, aa_b, bb_b, out=ob, check_guard=False)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        iters = 200
        for _ in range(iters):
            drv.run_op(name, xb, zb, aa_b, bb_b, out=ob, check_guard=False)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        gbs = (iters * n_bw * 12) / dt / 1e9

        tol = 2e-5 if mode in (4, 5, 7) else 2e-6
        assert oob_ok, f"OOB canary tripped on {name}!"
        assert max_rel <= tol or max_abs <= tol, f"Parity failed on {name}: abs={max_abs}, rel={max_rel}"
        report["kernels"][name] = {
            "mode": mode,
            "formula": desc,
            "cubin_bytes": 2984,
            "cubin_sha256": drv.shas[name],
            "max_abs_err": max_abs,
            "max_rel_err": max_rel,
            "oob_canary_ok": oob_ok,
            "bandwidth_gbs": round(gbs, 2),
        }
        print(f"[GPU OK mode={mode}] {name:20s} abs={max_abs:.2e} rel={max_rel:.2e} oob={oob_ok} bw={gbs:6.1f} GB/s")

    # Live GPU (modes 4, 7, 5) <-> CPU (rattle_cpu_mc_mixture_nll_f32) Parity on Sakana §5.4 bimodal trajectories!
    M, Tm, V = 16, 4, 256
    rng = np.random.default_rng(777)
    traj_np = rng.normal(-3.0, 1.5, size=(M, Tm, V)).astype(np.float32)
    targets_np = np.array([17, 65, 101, 212], dtype=np.uint64)
    for m in range(M):
        for t in range(Tm):
            if m % 2 == 0:
                traj_np[m, t, int(targets_np[t])] = 4.5
            else:
                traj_np[m, t, int(targets_np[t]) ^ 3] = 4.5

    # GPU computation strictly via proved Rattle SASS kernels: MUFU.EX2 (mode 4) + MUFU.RCP (mode 7) + MUFU.LG2 (mode 5)!
    traj_g = torch.from_numpy(traj_np).to(dev)
    row_max = traj_g.max(dim=-1, keepdim=True).values.expand_as(traj_g).contiguous()
    exp_g = drv.run_op("rgpu_exp2_shift_f32", traj_g, row_max, 1.44269504, 0.0)
    denom_g = exp_g.sum(dim=-1, keepdim=True).expand_as(exp_g).contiguous()
    probs_g = drv.run_op("rgpu_rcp_scale_f32", exp_g, denom_g, 1.0, 0.0)
    tgt_idx = torch.tensor(targets_np.astype(np.int64), device=dev).view(1, Tm, 1).expand(M, Tm, 1)
    py_g = probs_g.gather(-1, tgt_idx).squeeze(-1).contiguous()  # (M, Tm)
    zeros_g = torch.zeros_like(py_g)
    single_nll_g = drv.run_op("rgpu_log2_nll_f32", py_g, zeros_g, -1.0, 1e-35)
    gpu_single_bpb = float(single_nll_g.mean().item())
    mean_py_g = py_g.mean(dim=0).contiguous()
    mix_nll_g = drv.run_op("rgpu_log2_nll_f32", mean_py_g, torch.zeros_like(mean_py_g), -1.0, 1e-35)
    gpu_mix_bpb = float(mix_nll_g.mean().item())
    gpu_jensen_gain = gpu_single_bpb - gpu_mix_bpb

    # CPU proved Rattle .so computation on exact same tensor!
    FP = ctypes.POINTER(ctypes.c_float)
    U64P = ctypes.POINTER(ctypes.c_uint64)
    buf_tr = np.zeros(32768, dtype=np.float32); buf_tr[:M*Tm*V] = traj_np.ravel()
    buf_tm = np.zeros(4, dtype=np.uint64); buf_tm[:Tm] = targets_np
    buf_mm = np.zeros(4, dtype=np.float32)
    assert drv.c_mcmix(buf_tr.ctypes.data_as(FP), buf_tm.ctypes.data_as(U64P), buf_mm.ctypes.data_as(FP), M, Tm, V) == 0
    cpu_single_bpb, cpu_mix_bpb, cpu_jensen_gain, cpu_ent_bpb = [float(x) for x in buf_mm]

    d_single = abs(gpu_single_bpb - cpu_single_bpb)
    d_mix = abs(gpu_mix_bpb - cpu_mix_bpb)
    d_gain = abs(gpu_jensen_gain - cpu_jensen_gain)
    assert d_single < 2e-5 and d_mix < 2e-5 and d_gain < 2e-5
    report["gpu_cpu_mc_mixture_parity"] = {
        "gpu_single_bpb": gpu_single_bpb,
        "cpu_single_bpb": cpu_single_bpb,
        "gpu_mix_bpb": gpu_mix_bpb,
        "cpu_mix_bpb": cpu_mix_bpb,
        "gpu_jensen_gain_bpb": gpu_jensen_gain,
        "cpu_jensen_gain_bpb": cpu_jensen_gain,
        "cpu_traj_entropy_bpb": cpu_ent_bpb,
        "max_gpu_cpu_diff_bpb": max(d_single, d_mix, d_gain),
        "total_sass_launches": drv.launches,
        "total_sass_elements": drv.elements,
    }
    print(f"[GPU<->CPU PARITY OK] single: GPU={gpu_single_bpb:.5f} CPU={cpu_single_bpb:.5f} | mix: GPU={gpu_mix_bpb:.5f} CPU={cpu_mix_bpb:.5f} | Jensen gain=+{gpu_jensen_gain:.5f} bpb (diff={max(d_single,d_mix,d_gain):.2e})")
    OUT_JSON.write_text(json.dumps(report, indent=2))
    print("ALL_8_GPU_CUBINS_AND_CPU_PARITY_VERIFIED_LIVE!")


if __name__ == "__main__":
    main()
