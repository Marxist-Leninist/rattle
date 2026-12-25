#!/usr/bin/env python3
import ctypes, hashlib, json, math, pathlib, time
import numpy as np
import torch

SO_PATH = pathlib.Path("/tmp/rattle_fp32_parity/rattle_gpu_fp32_contracts_proved.so")
U32 = 2.0 ** -24       # 5.960464477539063e-08
ETA32 = 2.0 ** -150    # 7.006492321624085e-46

libcuda = ctypes.CDLL("libcuda.so.1")
libcuda.cuInit(0)

class ProvedGpuCpuParityHarness:
    def __init__(self, so_path: pathlib.Path):
        self.rlib = ctypes.CDLL(str(so_path))
        U8P = ctypes.POINTER(ctypes.c_uint8)
        FP = ctypes.POINTER(ctypes.c_float)

        self.c_emit = self.rlib.rattle_emit_sm75_cubin_v2
        self.c_emit.argtypes = [ctypes.c_uint64, U8P]
        self.c_emit.restype = ctypes.c_uint64

        self.c_launch = self.rlib.rattle_gpu_launch_allowed
        self.c_launch.argtypes = [ctypes.c_uint64] * 6
        self.c_launch.restype = ctypes.c_int64

        for fn in [
            "rattle_cpu_fwd_axpby_f32", "rattle_cpu_fwd_mul_add_f32",
            "rattle_cpu_fwd_relu_axpby_f32", "rattle_cpu_fwd_sqdiff_f32",
            "rattle_cpu_fwd_euler_f32", "rattle_cpu_fwd_add_clamp_f32",
            "rattle_cpu_adamw_m2_f32",
        ]:
            f = getattr(self.rlib, fn)
            f.argtypes = [ctypes.c_size_t, FP, FP, ctypes.c_float, ctypes.c_float, FP]
            f.restype = ctypes.c_int64

        self.rlib.rattle_cpu_bwd_axpby_f32.argtypes = [ctypes.c_size_t, FP, ctypes.c_float, ctypes.c_float, FP, FP]
        self.rlib.rattle_cpu_bwd_axpby_f32.restype = ctypes.c_int64

        self.rlib.rattle_cpu_bwd_sqdiff_f32.argtypes = [ctypes.c_size_t, FP, FP, ctypes.c_float, FP]
        self.rlib.rattle_cpu_bwd_sqdiff_f32.restype = ctypes.c_int64

        self.rlib.rattle_cpu_bwd_euler_f32.argtypes = [ctypes.c_size_t, FP, ctypes.c_float, FP, FP]
        self.rlib.rattle_cpu_bwd_euler_f32.restype = ctypes.c_int64

        self.rlib.rattle_certify_fp32_parity_f32.argtypes = [ctypes.c_size_t, FP, FP, FP, ctypes.c_float, FP]
        self.rlib.rattle_certify_fp32_parity_f32.restype = ctypes.c_int64

        self.mods = {}
        self.funcs = {}
        self.cubin_sha256 = {}
        _ = torch.zeros(1, device="cuda")
        torch.cuda.synchronize()

        for mode in range(12):
            buf = (ctypes.c_uint8 * 2984)()
            nbytes = self.c_emit(mode, buf)
            assert nbytes == 2984, f"mode {mode} returned {nbytes}"
            raw = bytes(buf)
            self.cubin_sha256[mode] = hashlib.sha256(raw).hexdigest()[:16]
            mod = ctypes.c_void_p()
            rc = libcuda.cuModuleLoadData(ctypes.byref(mod), raw)
            assert rc == 0, f"cuModuleLoadData mode {mode} rc={rc}"
            fn = ctypes.c_void_p()
            rc = libcuda.cuModuleGetFunction(ctypes.byref(fn), mod, b"rgpu_tensor_f32")
            assert rc == 0, f"cuModuleGetFunction mode {mode} rc={rc}"
            self.mods[mode] = mod
            self.funcs[mode] = fn

    def launch_gpu(self, mode: int, x_t: torch.Tensor, z_t: torch.Tensor, a: float, b: float) -> torch.Tensor:
        n = x_t.numel()
        out_t = torch.empty_like(x_t)
        threads = 256
        blocks = (n + threads - 1) // threads
        ok = self.c_launch(blocks, threads, n, out_t.data_ptr(), x_t.data_ptr(), z_t.data_ptr())
        assert ok == 1, f"rattle_gpu_launch_allowed rejected mode {mode}"
        p_out = ctypes.c_uint64(out_t.data_ptr())
        p_x = ctypes.c_uint64(x_t.data_ptr())
        p_z = ctypes.c_uint64(z_t.data_ptr())
        p_a = ctypes.c_float(a)
        p_b = ctypes.c_float(b)
        p_n = ctypes.c_uint64(n)
        params = (ctypes.c_void_p * 6)(
            ctypes.addressof(p_out), ctypes.addressof(p_x), ctypes.addressof(p_z),
            ctypes.addressof(p_a), ctypes.addressof(p_b), ctypes.addressof(p_n),
        )
        rc = libcuda.cuLaunchKernel(
            self.funcs[mode], blocks, 1, 1, threads, 1, 1, 0, None, params, None
        )
        assert rc == 0, f"cuLaunchKernel mode {mode} rc={rc}"
        torch.cuda.synchronize()
        return out_t

def as_fp(arr: np.ndarray):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

def env_axpby_fwd(x, z, a, b):
    return U32 * np.abs(z * b + x * a) + (1.0 + U32) * (U32 * np.abs(x * a) + ETA32) + ETA32

def env_ffma_vs_nofma(p, q, acc):
    return (2.0 * U32) * np.abs(p * q + acc) + (1.0 + U32) * (U32 * np.abs(p * q) + ETA32) + 2.0 * ETA32

def env_mul_add_fwd(x, z, a, b):
    return U32 * np.abs(a * (x * z + b)) + (1.0 + U32) * (np.abs(a) * (U32 * np.abs(x * z + b) + ETA32)) + ETA32

def env_mul_add_parity(x, z, a, b):
    t = U32 * np.abs(x * z + b) + (1.0 + U32) * (U32 * np.abs(x * z) + ETA32) + ETA32
    return (2.0 * U32) * np.abs(a * (x * z + b)) + (1.0 + U32) * (np.abs(a) * (U32 * np.abs(x * z + b) + ETA32)) + (1.0 + U32) * (np.abs(a) * t) + 2.0 * ETA32

def env_sqdiff_fwd(x, z, a, b):
    ds = x - z
    ed = U32 * np.abs(ds) + ETA32
    quad = (2.0 * np.abs(ds) + ed) * ed
    e2 = U32 * (np.abs(ds * ds) + quad) + quad + ETA32
    return U32 * np.abs(a * (ds * ds) + b) + (1.0 + U32) * (np.abs(a) * e2) + ETA32

def env_sqdiff_bwd(x, z, two_a):
    ds = x - z
    return U32 * np.abs(two_a * ds) + (1.0 + U32) * (np.abs(two_a) * (U32 * np.abs(ds) + ETA32)) + ETA32

def env_euler_fwd(x, z, a, b):
    ed = U32 * np.abs(x - z) + ETA32
    er = U32 * np.abs(x + a * (x - z)) + (1.0 + U32) * (np.abs(a) * ed) + ETA32
    return U32 * np.abs(x + a * (x - z) + b) + (1.0 + U32) * er + ETA32

def env_euler_parity(x32, z32, a32, b32):
    d32 = np.float32(np.float32(-z32) + x32)
    r_gpu64 = np.float64(np.float32(np.float64(d32) * np.float64(a32) + np.float64(x32)))
    r_cpu32 = np.float32(x32 + np.float32(d32 * a32))
    return U32 * np.abs(r_gpu64 + np.float64(b32)) + U32 * np.abs(np.float64(r_cpu32) + np.float64(b32)) + env_ffma_vs_nofma(np.float64(d32), np.float64(a32), np.float64(x32)) + 2.0 * ETA32

def env_adamw_m2(v, g, a, b):
    ebg2 = U32 * np.abs(b * (g * g)) + (1.0 + U32) * (np.abs(b) * (U32 * np.abs(g * g) + ETA32)) + ETA32
    return U32 * np.abs(a * v + b * (g * g)) + (1.0 + U32) * ebg2 + ETA32

def make_regimes(n=16384):
    rng = np.random.default_rng(20261225)
    regimes = {}
    regimes["normal_unit"] = (
        rng.standard_normal(n).astype(np.float32),
        rng.standard_normal(n).astype(np.float32),
        np.float32(0.7312593), np.float32(-0.4193721),
    )
    x_c = rng.uniform(-100.0, 100.0, size=n).astype(np.float32)
    a_c = np.float32(1.3719283)
    b_c = np.float32(-1.3719283)
    z_c = (x_c + rng.uniform(-1e-4, 1e-4, size=n)).astype(np.float32)
    regimes["catastrophic_cancellation"] = (x_c, z_c, a_c, b_c)
    regimes["high_magnitude_box"] = (
        rng.uniform(-500000.0, 500000.0, size=n).astype(np.float32),
        rng.uniform(-500000.0, 500000.0, size=n).astype(np.float32),
        np.float32(137.5), np.float32(-89.25),
    )
    regimes["tiny_near_subnormal"] = (
        (rng.uniform(-1.0, 1.0, size=n) * 1e-18).astype(np.float32),
        (rng.uniform(-1.0, 1.0, size=n) * 1e-18).astype(np.float32),
        np.float32(1.25e-5), np.float32(-0.875e-5),
    )
    edges = np.array([0.0, -0.0, 1.0, -1.0, 1048576.0, -1048576.0, 0.5, -0.5, 1e-7, -1e-7, 256.0, -256.0], dtype=np.float32)
    x_e = rng.choice(edges, size=n).astype(np.float32)
    z_e = rng.choice(edges, size=n).astype(np.float32)
    regimes["mixed_edges_and_box_corners"] = (x_e, z_e, np.float32(0.9375), np.float32(0.0625))
    return regimes

def main():
    t0 = time.time()
    h = ProvedGpuCpuParityHarness(SO_PATH)
    N = 16384
    regimes = make_regimes(N)
    def pad65k(a):
        out = np.zeros(65536, dtype=np.float32)
        out[:len(a)] = a
        return out

    report = {
        "gpu_name": torch.cuda.get_device_name(0),
        "so_sha256": hashlib.sha256(SO_PATH.read_bytes()).hexdigest(),
        "so_bytes": SO_PATH.stat().st_size,
        "elements_per_regime": N,
        "regimes": list(regimes.keys()),
        "cubin_sha256_12": h.cubin_sha256,
        "kernels": {},
        "sfu_5modes_sanity": {},
        "fail_closed_runtime_guards": {},
    }

    def check_stats(name, gpu_np, cpu_np, exact64, proved_err64, proved_par64, extra=None):
        all_fin = bool(np.all(np.isfinite(gpu_np)) and np.all(np.isfinite(cpu_np)))
        err_vs_exact = np.abs(gpu_np.astype(np.float64) - exact64)
        err_vs_cpu = np.abs(gpu_np.astype(np.float64) - cpu_np.astype(np.float64))
        exact_viol = int(np.sum(err_vs_exact > proved_err64 + 1e-50))
        par_viol = int(np.sum(err_vs_cpu > proved_par64 + 1e-50))
        r_exact = float(np.max(np.where(proved_err64 > 0, err_vs_exact / proved_err64, 0.0)))
        r_par = float(np.max(np.where(proved_par64 > 0, err_vs_cpu / proved_par64, np.where(err_vs_cpu > 0, np.inf, 0.0))))
        bit_exact_pct = float(100.0 * np.mean(gpu_np.view(np.uint32) == cpu_np.view(np.uint32)))
        d = {
            "all_finite": all_fin,
            "max_abs_err_exact64": float(np.max(err_vs_exact)),
            "max_rnd_ratio": round(r_exact, 5),
            "rnd_viol": exact_viol,
            "max_gpu_cpu_diff": float(np.max(err_vs_cpu)),
            "max_par_ratio": round(r_par, 5),
            "par_viol": par_viol,
            "bit_exact_pct": round(bit_exact_pct, 2),
        }
        if extra:
            d.update(extra)
        assert all_fin and exact_viol == 0 and par_viol == 0, f"FAILED {name}: {d}"
        return d

    def init_k():
        return {"elems": 0, "rnd_viol": 0, "par_viol": 0,
                "max_rnd_ratio": 0.0, "max_par_ratio": 0.0, "max_gpu_cpu_diff": 0.0,
                "min_bit_exact_pct": 100.0}

    knames = [
        "mode0_fwd_axpby", "mode0_bwd_axpby_gx", "mode0_bwd_axpby_gz",
        "mode1_fwd_mul_add", "mode2_fwd_relu_axpby",
        "mode3_fwd_sqdiff", "mode3_bwd_sqdiff",
        "mode6_fwd_euler", "mode6_bwd_euler_detached", "mode6_bwd_euler_attached",
        "mode8_fwd_add_clamp", "mode11_adamw_m2",
    ]
    for k in knames:
        report["kernels"][k] = init_k()

    def rec(k, rname, d):
        rk = report["kernels"][k]
        rk["elems"] += N
        rk["rnd_viol"] += d["rnd_viol"]
        rk["par_viol"] += d["par_viol"]
        rk["max_rnd_ratio"] = max(rk["max_rnd_ratio"], d["max_rnd_ratio"])
        rk["max_par_ratio"] = max(rk["max_par_ratio"], d["max_par_ratio"])
        rk["max_gpu_cpu_diff"] = max(rk["max_gpu_cpu_diff"], d["max_gpu_cpu_diff"])
        rk["min_bit_exact_pct"] = min(rk["min_bit_exact_pct"], d["bit_exact_pct"])

    for rname, (x_np, z_np, a32, b32) in regimes.items():
        x64, z64, a64, b64 = x_np.astype(np.float64), z_np.astype(np.float64), float(a32), float(b32)
        x_t = torch.from_numpy(x_np).cuda()
        z_t = torch.from_numpy(z_np).cuda()
        x_p, z_p = pad65k(x_np), pad65k(z_np)
        c_out = np.zeros(65536, dtype=np.float32)
        c_out2 = np.zeros(65536, dtype=np.float32)
        stats = np.zeros(4, dtype=np.float32)

        # 1. Mode 0 Forward
        g0 = h.launch_gpu(0, x_t, z_t, a64, b64).cpu().numpy()
        assert h.rlib.rattle_cpu_fwd_axpby_f32(N, as_fp(x_p), as_fp(z_p), a32, b32, as_fp(c_out)) == 0
        c0 = c_out[:N].copy()
        t_xa = np.float32(x_np * a32).astype(np.float64)
        mag = pad65k(np.abs(z_np * b32) + np.abs(x_np * a32))
        rc_cert = h.rlib.rattle_certify_fp32_parity_f32(N, as_fp(pad65k(g0)), as_fp(c_out), as_fp(mag), ctypes.c_float(4.0), as_fp(stats))
        assert rc_cert == 0, f"certify failed mode0 {rname}: rc={rc_cert} stats={stats}"
        rec("mode0_fwd_axpby", rname, check_stats(
            f"mode0_fwd/{rname}", g0, c0, a64 * x64 + b64 * z64,
            env_axpby_fwd(x64, z64, a64, b64), env_ffma_vs_nofma(z64, b64, t_xa),
        ))

        # 2. Mode 0 Backward
        z0_t = torch.zeros_like(x_t)
        ggx = h.launch_gpu(0, x_t, z0_t, a64, 0.0).cpu().numpy()
        ggz = h.launch_gpu(0, x_t, z0_t, b64, 0.0).cpu().numpy()
        assert h.rlib.rattle_cpu_bwd_axpby_f32(N, as_fp(x_p), a32, b32, as_fp(c_out), as_fp(c_out2)) == 0
        cgx, cgz = c_out[:N].copy(), c_out2[:N].copy()
        rec("mode0_bwd_axpby_gx", rname, check_stats(
            f"mode0_bwd_gx/{rname}", ggx, cgx, a64 * x64,
            U32 * np.abs(a64 * x64) + ETA32, np.zeros(N, dtype=np.float64),
        ))
        rec("mode0_bwd_axpby_gz", rname, check_stats(
            f"mode0_bwd_gz/{rname}", ggz, cgz, b64 * x64,
            U32 * np.abs(b64 * x64) + ETA32, np.zeros(N, dtype=np.float64),
        ))

        # 3. Mode 1 Forward
        g1 = h.launch_gpu(1, x_t, z_t, a64, b64).cpu().numpy()
        assert h.rlib.rattle_cpu_fwd_mul_add_f32(N, as_fp(x_p), as_fp(z_p), a32, b32, as_fp(c_out)) == 0
        c1 = c_out[:N].copy()
        rec("mode1_fwd_mul_add", rname, check_stats(
            f"mode1_fwd/{rname}", g1, c1, a64 * (x64 * z64 + b64),
            env_mul_add_fwd(x64, z64, a64, b64), env_mul_add_parity(x64, z64, a64, b64),
        ))

        # 4. Mode 2 Forward
        g2 = h.launch_gpu(2, x_t, z_t, a64, b64).cpu().numpy()
        assert h.rlib.rattle_cpu_fwd_relu_axpby_f32(N, as_fp(x_p), as_fp(z_p), a32, b32, as_fp(c_out)) == 0
        c2 = c_out[:N].copy()
        assert float(np.min(g2)) >= 0.0 and float(np.min(c2)) >= 0.0
        rec("mode2_fwd_relu_axpby", rname, check_stats(
            f"mode2_fwd/{rname}", g2, c2, np.maximum(0.0, a64 * x64 + b64 * z64),
            env_axpby_fwd(x64, z64, a64, b64), env_ffma_vs_nofma(z64, b64, t_xa),
        ))

        # 5. Mode 3 Forward
        g3 = h.launch_gpu(3, x_t, z_t, a64, b64).cpu().numpy()
        assert h.rlib.rattle_cpu_fwd_sqdiff_f32(N, as_fp(x_p), as_fp(z_p), a32, b32, as_fp(c_out)) == 0
        c3 = c_out[:N].copy()
        d32_sq = np.float32(np.float32(x_np - z_np) * np.float32(x_np - z_np)).astype(np.float64)
        rec("mode3_fwd_sqdiff", rname, check_stats(
            f"mode3_fwd/{rname}", g3, c3, a64 * ((x64 - z64) ** 2) + b64,
            env_sqdiff_fwd(x64, z64, a64, b64), env_ffma_vs_nofma(d32_sq, a64, b64),
        ))

        # 6. Mode 3 Backward
        d_t = h.launch_gpu(0, x_t, z_t, 1.0, -1.0)
        g3b = h.launch_gpu(0, d_t, z0_t, a64, 0.0).cpu().numpy()
        assert h.rlib.rattle_cpu_bwd_sqdiff_f32(N, as_fp(x_p), as_fp(z_p), a32, as_fp(c_out)) == 0
        c3b = c_out[:N].copy()
        rec("mode3_bwd_sqdiff", rname, check_stats(
            f"mode3_bwd/{rname}", g3b, c3b, a64 * (x64 - z64),
            env_sqdiff_bwd(x64, z64, a64), np.zeros(N, dtype=np.float64),
        ))

        # 7. Mode 6 Forward
        g6 = h.launch_gpu(6, x_t, z_t, a64, b64).cpu().numpy()
        assert h.rlib.rattle_cpu_fwd_euler_f32(N, as_fp(x_p), as_fp(z_p), a32, b32, as_fp(c_out)) == 0
        c6 = c_out[:N].copy()
        rec("mode6_fwd_euler", rname, check_stats(
            f"mode6_fwd/{rname}", g6, c6, x64 + a64 * (x64 - z64) + b64,
            env_euler_fwd(x64, z64, a64, b64), env_euler_parity(x_np, z_np, a32, b32),
        ))

        # 8. Mode 6 Backward (detached & attached + detached-vs-attached gap theorem)
        g6_det = h.launch_gpu(0, x_t, z0_t, -a64, 0.0).cpu().numpy()
        g6_att = h.launch_gpu(0, x_t, x_t, 1.0, a64).cpu().numpy()
        assert h.rlib.rattle_cpu_bwd_euler_f32(N, as_fp(x_p), a32, as_fp(c_out), as_fp(c_out2)) == 0
        c6_det, c6_att = c_out[:N].copy(), c_out2[:N].copy()
        gap_obs = np.abs((g6_att.astype(np.float64) - g6_det.astype(np.float64)) - (1.0 + 2.0 * a64) * x64)
        gap_bnd = U32 * np.abs((1.0 + a64) * x64) + U32 * np.abs((-a64) * x64) + 2.0 * ETA32
        assert int(np.sum(gap_obs > gap_bnd + 1e-50)) == 0
        rec("mode6_bwd_euler_detached", rname, check_stats(
            f"mode6_bwd_det/{rname}", g6_det, c6_det, (-a64) * x64,
            U32 * np.abs((-a64) * x64) + ETA32, np.zeros(N, dtype=np.float64),
        ))
        rec("mode6_bwd_euler_attached", rname, check_stats(
            f"mode6_bwd_att/{rname}", g6_att, c6_att, (1.0 + a64) * x64,
            U32 * np.abs((1.0 + a64) * x64) + ETA32, env_ffma_vs_nofma(x64, a64, x64),
        ))

        # 9. Mode 8 Forward (PROVED 0-ULP BIT-EXACT CPU<->GPU PARITY!)
        lo32, hi32 = np.float32(min(a64, b64)), np.float32(max(a64, b64))
        if lo32 == hi32:
            hi32 = np.float32(float(lo32) + 1.0)
        g8 = h.launch_gpu(8, x_t, z_t, float(lo32), float(hi32)).cpu().numpy()
        assert h.rlib.rattle_cpu_fwd_add_clamp_f32(N, as_fp(x_p), as_fp(z_p), lo32, hi32, as_fp(c_out)) == 0
        c8 = c_out[:N].copy()
        assert float(np.min(g8)) >= float(lo32) and float(np.max(g8)) <= float(hi32)
        rec("mode8_fwd_add_clamp", rname, check_stats(
            f"mode8_fwd/{rname}", g8, c8, np.clip(x64 + z64, float(lo32), float(hi32)),
            U32 * np.abs(x64 + z64) + ETA32, np.zeros(N, dtype=np.float64),
        ))

        # 10. Mode 11 AdamW 2nd moment
        v_np = np.abs(x_np)
        v_t = torch.from_numpy(v_np).cuda()
        v_p = pad65k(v_np)
        beta2 = np.float32(0.999)
        one_mb2 = np.float32(0.001)
        g11 = h.launch_gpu(11, v_t, z_t, float(beta2), float(one_mb2)).cpu().numpy()
        assert h.rlib.rattle_cpu_adamw_m2_f32(N, as_fp(v_p), as_fp(z_p), beta2, one_mb2, as_fp(c_out)) == 0
        c11 = c_out[:N].copy()
        assert float(np.min(g11)) >= 0.0 and float(np.min(c11)) >= 0.0
        bg2_32 = np.float32(np.float32(z_np * z_np) * one_mb2).astype(np.float64)
        rec("mode11_adamw_m2", rname, check_stats(
            f"mode11_adamw_m2/{rname}", g11, c11,
            float(beta2) * v_np.astype(np.float64) + float(one_mb2) * (z64 * z64),
            env_adamw_m2(v_np.astype(np.float64), z64, float(beta2), float(one_mb2)),
            env_ffma_vs_nofma(v_np.astype(np.float64), float(beta2), bg2_32),
        ))

    # SFU 5 modes sanity
    xs = torch.rand(16384, device="cuda", dtype=torch.float32) * 2.0 + 0.5
    zs = torch.rand(16384, device="cuda", dtype=torch.float32) * 2.0 + 0.5
    sfu_refs = {
        4: (lambda x, z, a, b: torch.exp2(a * (x - z) + b), 0.7, 0.2),
        5: (lambda x, z, a, b: a * torch.log2(x + b) + z, 0.8, 0.5),
        7: (lambda x, z, a, b: (a * x) / (z + b), 1.3, 0.5),
        9: (lambda x, z, a, b: a * x * torch.rsqrt(z + b), 1.2, 0.25),
        10: (lambda x, z, a, b: x * torch.clamp(a * torch.rsqrt(z + b), max=1.0), 0.9, 0.25),
    }
    for m, (ref_fn, aa, bb) in sfu_refs.items():
        got = h.launch_gpu(m, xs, zs, aa, bb)
        ref = ref_fn(xs, zs, aa, bb)
        max_rel = float(torch.max(torch.abs(got - ref) / torch.clamp(torch.abs(ref), min=1.0)).item())
        assert bool(torch.all(torch.isfinite(got)).item()) and max_rel < 1e-5
        report["sfu_5modes_sanity"][f"mode{m}"] = {"all_finite": True, "max_rel_err": round(max_rel, 9)}

    # Fail-closed runtime guards
    z65 = np.zeros(65536, dtype=np.float32)
    out65 = np.zeros(65536, dtype=np.float32)
    nan_arr = z65.copy(); nan_arr[7] = np.float32("nan")
    oob_box = z65.copy(); oob_box[3] = np.float32(2000000.0)
    neg_v = z65.copy(); neg_v[2] = np.float32(-0.01)
    bad_gpu = np.ones(65536, dtype=np.float32)
    good_cpu = np.ones(65536, dtype=np.float32)
    bad_gpu[5] = np.float32(1.0 + 1e-4)
    st4 = np.zeros(4, dtype=np.float32)

    guards = {
        "nan_input_axpby_rc": int(h.rlib.rattle_cpu_fwd_axpby_f32(16, as_fp(nan_arr), as_fp(z65), 1.0, 1.0, as_fp(out65))),
        "out_of_box_2e6_axpby_rc": int(h.rlib.rattle_cpu_fwd_axpby_f32(16, as_fp(oob_box), as_fp(z65), 1.0, 1.0, as_fp(out65))),
        "inverted_clamp_bounds_rc": int(h.rlib.rattle_cpu_fwd_add_clamp_f32(16, as_fp(z65), as_fp(z65), 5.0, 1.0, as_fp(out65))),
        "negative_v_adamw_m2_rc": int(h.rlib.rattle_cpu_adamw_m2_f32(16, as_fp(neg_v), as_fp(z65), 0.999, 0.001, as_fp(out65))),
        "negative_beta_adamw_m2_rc": int(h.rlib.rattle_cpu_adamw_m2_f32(16, as_fp(z65), as_fp(z65), -0.1, 0.001, as_fp(out65))),
        "certifier_rejects_1e4_drift_rc": int(h.rlib.rattle_certify_fp32_parity_f32(16, as_fp(bad_gpu), as_fp(good_cpu), as_fp(good_cpu), 4.0, as_fp(st4))),
        "certifier_rejects_nan_gpu_rc": int(h.rlib.rattle_certify_fp32_parity_f32(16, as_fp(nan_arr), as_fp(good_cpu), as_fp(good_cpu), 4.0, as_fp(st4))),
        "oob_n_65537_rc": int(h.rlib.rattle_cpu_fwd_axpby_f32(65537, as_fp(z65), as_fp(z65), 1.0, 1.0, as_fp(out65))),
    }
    assert guards["nan_input_axpby_rc"] == -2
    assert guards["out_of_box_2e6_axpby_rc"] == -2
    assert guards["inverted_clamp_bounds_rc"] == -3
    assert guards["negative_v_adamw_m2_rc"] == -2
    assert guards["negative_beta_adamw_m2_rc"] == -2
    assert guards["certifier_rejects_1e4_drift_rc"] == -4
    assert guards["certifier_rejects_nan_gpu_rc"] == -3
    assert guards["oob_n_65537_rc"] == -1
    report["fail_closed_runtime_guards"] = guards
    report["total_wall_s"] = round(time.time() - t0, 2)
    report["total_verified_elements"] = sum(v["elems"] for v in report["kernels"].values())
    report["total_rounding_violations"] = sum(v["rnd_viol"] for v in report["kernels"].values())
    report["total_parity_violations"] = sum(v["par_viol"] for v in report["kernels"].values())

    print("LIVE_GPU_PARITY_JSON_START")
    print(json.dumps(report, indent=2))
    print("LIVE_GPU_PARITY_JSON_END")

if __name__ == "__main__":
    main()
