#!/usr/bin/env python3
"""Same-machine physical CPU (Rattle AVX2) vs GPU (Rattle sm_75 PTX) boundary calibration.
Tests naive global linear vs weighted linear vs piecewise cache/PCIe-knee vs nonlinear power-floor
models strictly on 5 preregistered WITHHELD sizes across 4 orders of magnitude (256..4,194,304 params).
"""
import ctypes, hashlib, json, math, os, pathlib, statistics, subprocess, sys, time
import numpy as np

SIZES = [256, 1024, 4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576, 2097152, 4194304]
TRAIN_SIZES = [256, 4096, 16384, 32768, 131072, 262144, 1048576, 4194304]
WITHHELD_SIZES = [1024, 8192, 65536, 524288, 2097152]

LR = np.float32(1.0e-3)
WD = np.float32(1.0e-2)
WD_FACTOR = np.float32(np.float32(1.0) - np.float32(LR * WD))
B1 = np.float32(0.9)
ONE_M_B1 = np.float32(np.float32(1.0) - B1)
B2 = np.float32(0.999)
ONE_M_B2 = np.float32(np.float32(1.0) - B2)
STEP = 7
INV_BC1 = np.float32(1.0 / (1.0 - float(B1) ** STEP))
INV_BC2 = np.float32(1.0 / (1.0 - float(B2) ** STEP))
EPS = np.float32(1.0e-8)

def sha256_file(p):
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()

def make_fixture(n, seed=20261224):
    rng = np.random.default_rng(seed + n)
    p = rng.standard_normal(n).astype(np.float32) * np.float32(0.25)
    g = rng.standard_normal(n).astype(np.float32) * np.float32(0.10)
    m = rng.standard_normal(n).astype(np.float32) * np.float32(0.05)
    v = (rng.random(n).astype(np.float32) * np.float32(0.02) + np.float32(1e-4))
    return p, g, m, v

def ref_numpy_adamw(p, g, m, v):
    mm = np.float32(B1) * m + np.float32(ONE_M_B1) * g
    vv = np.float32(B2) * v + np.float32(ONE_M_B2) * (g * g)
    m_hat = mm * np.float32(INV_BC1)
    v_hat = vv * np.float32(INV_BC2)
    denom = np.sqrt(v_hat) + np.float32(EPS)
    step = (np.float32(LR) * m_hat) / denom
    p_new = (p * np.float32(WD_FACTOR)) - step
    return p_new, mm, vv

class CudaDriver:
    def __init__(self, cubin_path):
        self.cu = ctypes.CDLL("libcuda.so.1")
        vp = ctypes.c_void_p
        u64 = ctypes.c_uint64
        sz = ctypes.c_size_t
        ci = ctypes.c_int
        cu32 = ctypes.c_uint32
        self.cu.cuInit.argtypes = [cu32]; self.cu.cuInit.restype = ci
        self.cu.cuDeviceGet.argtypes = [vp, ci]; self.cu.cuDeviceGet.restype = ci
        self.cu.cuDeviceGetName.argtypes = [ctypes.c_char_p, ci, ci]; self.cu.cuDeviceGetName.restype = ci
        self.cu.cuDeviceGetAttribute.argtypes = [vp, ci, ci]; self.cu.cuDeviceGetAttribute.restype = ci
        self.cu.cuCtxCreate_v2.argtypes = [vp, cu32, ci]; self.cu.cuCtxCreate_v2.restype = ci
        self.cu.cuCtxDestroy_v2.argtypes = [vp]; self.cu.cuCtxDestroy_v2.restype = ci
        self.cu.cuMemGetInfo_v2.argtypes = [vp, vp]; self.cu.cuMemGetInfo_v2.restype = ci
        self.cu.cuModuleLoad.argtypes = [vp, ctypes.c_char_p]; self.cu.cuModuleLoad.restype = ci
        self.cu.cuModuleGetFunction.argtypes = [vp, vp, ctypes.c_char_p]; self.cu.cuModuleGetFunction.restype = ci
        self.cu.cuStreamCreate.argtypes = [vp, cu32]; self.cu.cuStreamCreate.restype = ci
        self.cu.cuStreamSynchronize.argtypes = [vp]; self.cu.cuStreamSynchronize.restype = ci
        self.cu.cuEventCreate.argtypes = [vp, cu32]; self.cu.cuEventCreate.restype = ci
        self.cu.cuEventRecord.argtypes = [vp, vp]; self.cu.cuEventRecord.restype = ci
        self.cu.cuEventElapsedTime.argtypes = [vp, vp, vp]; self.cu.cuEventElapsedTime.restype = ci
        self.cu.cuMemAlloc_v2.argtypes = [vp, sz]; self.cu.cuMemAlloc_v2.restype = ci
        self.cu.cuMemFree_v2.argtypes = [u64]; self.cu.cuMemFree_v2.restype = ci
        self.cu.cuMemAllocHost_v2.argtypes = [vp, sz]; self.cu.cuMemAllocHost_v2.restype = ci
        self.cu.cuMemFreeHost.argtypes = [vp]; self.cu.cuMemFreeHost.restype = ci
        self.cu.cuMemcpyHtoDAsync_v2.argtypes = [u64, vp, sz, vp]; self.cu.cuMemcpyHtoDAsync_v2.restype = ci
        self.cu.cuMemcpyDtoHAsync_v2.argtypes = [vp, u64, sz, vp]; self.cu.cuMemcpyDtoHAsync_v2.restype = ci
        self.cu.cuLaunchKernel.argtypes = [vp, cu32, cu32, cu32, cu32, cu32, cu32, cu32, vp, vp, vp]
        self.cu.cuLaunchKernel.restype = ci

        self._chk(self.cu.cuInit(0), "cuInit")
        self.dev = ctypes.c_int()
        self._chk(self.cu.cuDeviceGet(ctypes.byref(self.dev), 0), "cuDeviceGet")
        name = ctypes.create_string_buffer(256)
        self._chk(self.cu.cuDeviceGetName(name, 256, self.dev), "cuDeviceGetName")
        self.dev_name = name.value.decode()
        maj, mino = ctypes.c_int(), ctypes.c_int()
        self._chk(self.cu.cuDeviceGetAttribute(ctypes.byref(maj), 75, self.dev), "sm_major")
        self._chk(self.cu.cuDeviceGetAttribute(ctypes.byref(mino), 76, self.dev), "sm_minor")
        self.sm_cap = maj.value * 10 + mino.value
        self.ctx = ctypes.c_void_p()
        self._chk(self.cu.cuCtxCreate_v2(ctypes.byref(self.ctx), 0, self.dev), "cuCtxCreate")
        free_b, total_b = ctypes.c_size_t(), ctypes.c_size_t()
        self._chk(self.cu.cuMemGetInfo_v2(ctypes.byref(free_b), ctypes.byref(total_b)), "cuMemGetInfo")
        self.vram_free = int(free_b.value)
        self.vram_total = int(total_b.value)
        self.mod = ctypes.c_void_p()
        self._chk(self.cu.cuModuleLoad(ctypes.byref(self.mod), str(cubin_path).encode()), "cuModuleLoad")
        self.fn = ctypes.c_void_p()
        self._chk(self.cu.cuModuleGetFunction(ctypes.byref(self.fn), self.mod, b"rattle_adamw_sm75"), "cuModuleGetFunction")
        self.stream = ctypes.c_void_p()
        self._chk(self.cu.cuStreamCreate(ctypes.byref(self.stream), 0), "cuStreamCreate")
        self.ev0 = ctypes.c_void_p()
        self.ev1 = ctypes.c_void_p()
        self._chk(self.cu.cuEventCreate(ctypes.byref(self.ev0), 0), "cuEventCreate0")
        self._chk(self.cu.cuEventCreate(ctypes.byref(self.ev1), 0), "cuEventCreate1")

    def _chk(self, rc, msg):
        if rc != 0:
            raise RuntimeError(f"CUDA error {rc} at {msg}")

    def alloc_dev(self, nbytes):
        ptr = ctypes.c_uint64()
        self._chk(self.cu.cuMemAlloc_v2(ctypes.byref(ptr), ctypes.c_size_t(nbytes)), "cuMemAlloc")
        return ptr

    def free_dev(self, ptr):
        self._chk(self.cu.cuMemFree_v2(ptr), "cuMemFree")

    def alloc_pinned(self, nbytes):
        ptr = ctypes.c_void_p()
        self._chk(self.cu.cuMemAllocHost_v2(ctypes.byref(ptr), ctypes.c_size_t(nbytes)), "cuMemAllocHost")
        return ptr

    def free_pinned(self, ptr):
        self._chk(self.cu.cuMemFreeHost(ptr), "cuMemFreeHost")

    def htod(self, dst_dev, src_ptr, nbytes):
        self._chk(self.cu.cuMemcpyHtoDAsync_v2(dst_dev, ctypes.c_void_p(src_ptr), ctypes.c_size_t(nbytes), self.stream), "htod")

    def dtoh(self, dst_ptr, src_dev, nbytes):
        self._chk(self.cu.cuMemcpyDtoHAsync_v2(ctypes.c_void_p(dst_ptr), src_dev, ctypes.c_size_t(nbytes), self.stream), "dtoh")

    def launch(self, dp, dg, dm, dv, n):
        c_n = ctypes.c_uint64(n)
        c_lr = ctypes.c_float(float(LR))
        c_wd = ctypes.c_float(float(WD_FACTOR))
        c_b1 = ctypes.c_float(float(B1))
        c_1mb1 = ctypes.c_float(float(ONE_M_B1))
        c_b2 = ctypes.c_float(float(B2))
        c_1mb2 = ctypes.c_float(float(ONE_M_B2))
        c_ibc1 = ctypes.c_float(float(INV_BC1))
        c_ibc2 = ctypes.c_float(float(INV_BC2))
        c_eps = ctypes.c_float(float(EPS))
        params = (ctypes.c_void_p * 14)(
            ctypes.addressof(dp), ctypes.addressof(dg), ctypes.addressof(dm), ctypes.addressof(dv),
            ctypes.addressof(c_n), ctypes.addressof(c_lr), ctypes.addressof(c_wd),
            ctypes.addressof(c_b1), ctypes.addressof(c_1mb1), ctypes.addressof(c_b2),
            ctypes.addressof(c_1mb2), ctypes.addressof(c_ibc1), ctypes.addressof(c_ibc2),
            ctypes.addressof(c_eps),
        )
        block = 256
        grid = (n + block - 1) // block
        self._chk(
            self.cu.cuLaunchKernel(
                self.fn, grid, 1, 1, block, 1, 1, 0, self.stream, params, None
            ),
            "cuLaunchKernel",
        )

    def sync(self):
        self._chk(self.cu.cuStreamSynchronize(self.stream), "cuStreamSynchronize")

    def event_ms(self):
        ms = ctypes.c_float()
        self._chk(self.cu.cuEventElapsedTime(ctypes.byref(ms), self.ev0, self.ev1), "cuEventElapsedTime")
        return float(ms.value)

    def close(self):
        self.cu.cuCtxDestroy_v2(self.ctx)


# ---- Boundary Model Fitting (strictly on TRAIN_SIZES) ----
def fit_ols_linear(xs, ys):
    xm, ym = statistics.mean(xs), statistics.mean(ys)
    b = sum((x - xm) * (y - ym) for x, y in zip(xs, ys)) / sum((x - xm) ** 2 for x in xs)
    a = ym - b * xm
    return {"model": "ols_linear", "a": a, "b": b, "nonnegative": bool(a >= 0 and b >= 0)}

def pred_linear(m, x):
    return m["a"] + m["b"] * x

def fit_wls_linear_nonneg(xs, ys):
    # Minimize sum_i ((a + b*x_i - y_i) / y_i)^2 subject to a >= 0, b >= 0
    ws = [1.0 / (y * y) for y in ys]
    s0 = sum(ws)
    s1 = sum(w * x for w, x in zip(ws, xs))
    s2 = sum(w * x * x for w, x in zip(ws, xs))
    t0 = sum(w * y for w, y in zip(ws, ys))
    t1 = sum(w * x * y for w, x, y in zip(ws, xs, ys))
    det = s0 * s2 - s1 * s1
    a = (s2 * t0 - s1 * t1) / det
    b = (s0 * t1 - s1 * t0) / det
    if a < 0:
        a = 0.0
        b = max(0.0, t1 / s2)
    if b < 0:
        b = 0.0
        a = max(0.0, t0 / s0)
    return {"model": "rel_wls_linear", "a": a, "b": b, "nonnegative": True}

def fit_piecewise_knee(xs, ys):
    # Two-regime piecewise linear: a + b1*min(x, knee) + b2*max(0, x-knee), a,b1,b2 >= 0
    # Candidate knees strictly interior points of TRAIN_SIZES
    best = None
    for knee in xs[1:-1]:
        # Build design matrix [1, min(x, knee), max(0, x-knee)] weighted by 1/y
        X = np.array([[1.0, min(float(x), float(knee)), max(0.0, float(x) - float(knee))] for x in xs], dtype=np.float64)
        y = np.array(ys, dtype=np.float64)
        w = 1.0 / y
        Xw = X * w[:, None]
        yw = y * w
        # Solve non-negative least squares over active subsets (3 vars -> 8 exact subsets!)
        best_sub = None
        for mask in range(1, 8):
            cols = [j for j in range(3) if (mask >> j) & 1]
            c_sub, *_ = np.linalg.lstsq(Xw[:, cols], yw, rcond=None)
            if np.all(c_sub >= -1e-12):
                c_full = np.zeros(3)
                for idx, j in enumerate(cols):
                    c_full[j] = max(0.0, float(c_sub[idx]))
                pred = X @ c_full
                loss = float(np.mean(((pred - y) / y) ** 2))
                if best_sub is None or loss < best_sub[0]:
                    best_sub = (loss, c_full)
        if best_sub is not None and (best is None or best_sub[0] < best[0]):
            best = (best_sub[0], knee, best_sub[1])
    loss, knee, c = best
    return {
        "model": "piecewise_knee",
        "a": float(c[0]), "b1": float(c[1]), "b2": float(c[2]),
        "knee": float(knee), "train_rel_mse": float(loss),
        "nonnegative": True,
    }

def fit_nonlinear_power_floor(xs, ys):
    # t(N) = a + b * N^gamma, a >= 0, b >= 0, gamma in [0.40, 1.50]
    best = None
    y = np.array(ys, dtype=np.float64)
    w = 1.0 / y
    for gi in range(40, 151):
        gamma = gi / 100.0
        z = np.array([float(x) ** gamma for x in xs], dtype=np.float64)
        X = np.column_stack([np.ones_like(z), z])
        Xw = X * w[:, None]
        yw = y * w
        c, *_ = np.linalg.lstsq(Xw, yw, rcond=None)
        if c[0] < 0:
            c = np.array([0.0, max(0.0, float(np.dot(Xw[:, 1], yw) / np.dot(Xw[:, 1], Xw[:, 1])))])
        if c[1] < 0:
            c = np.array([max(0.0, float(np.dot(Xw[:, 0], yw) / np.dot(Xw[:, 0], Xw[:, 0]))), 0.0])
        pred = X @ c
        loss = float(np.mean(((pred - y) / y) ** 2))
        if best is None or loss < best[0]:
            best = (loss, gamma, float(c[0]), float(c[1]))
    loss, gamma, a, b = best
    return {"model": "nonlinear_power_floor", "a": a, "b": b, "gamma": gamma, "train_rel_mse": float(loss), "nonnegative": True}

def eval_model(m, x, rattle_lib=None):
    k = m["model"]
    if k in ("ols_linear", "rel_wls_linear"):
        return m["a"] + m["b"] * x
    elif k == "piecewise_knee":
        if rattle_lib is not None:
            return float(rattle_lib.rattle_piecewise_predict_f64(m["a"], m["b1"], m["b2"], m["knee"], float(x)))
        return m["a"] + m["b1"] * min(x, m["knee"]) + m["b2"] * max(0.0, x - m["knee"])
    elif k == "nonlinear_power_floor":
        return m["a"] + m["b"] * (float(x) ** m["gamma"])
    raise ValueError(k)

def metrics_on_split(m, xs, ys, rattle_lib=None):
    errs = []
    preds = {}
    for x, y in zip(xs, ys):
        pr = eval_model(m, x, rattle_lib)
        preds[str(x)] = round(pr, 2)
        errs.append(abs(pr - y) / y)
    return {
        "mape_pct": round(100.0 * statistics.mean(errs), 3),
        "max_rel_err_pct": round(100.0 * max(errs), 3),
        "preds_ns": preds,
    }

def main():
    root = pathlib.Path(__file__).resolve().parent
    ptx_path = root / "adamw_boundary_sm75.ptx"
    cubin_path = root / "adamw_boundary_sm75.cubin"

    # Assemble Rattle-emitted PTX with ptxas
    ptxas = subprocess.run(
        ["ptxas", "-arch=sm_75", "-O3", "-v", str(ptx_path), "-o", str(cubin_path)],
        capture_output=True, text=True, check=True,
    )
    ptxas_log = (ptxas.stdout + "\n" + ptxas.stderr).strip()
    print("PTXAS:", ptxas_log, flush=True)

    # Load native Rattle AVX2 CPU engine
    rlib = ctypes.CDLL(str(root / "librattle_boundary_engine.so"))
    rlib.rattle_adamw_cpu_f32.argtypes = [
        ctypes.c_void_p, ctypes.c_size_t,
        ctypes.c_void_p, ctypes.c_size_t,
        ctypes.c_void_p, ctypes.c_size_t,
        ctypes.c_void_p, ctypes.c_size_t,
        ctypes.c_uint64,
        ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
    ]
    rlib.rattle_adamw_cpu_f32.restype = ctypes.c_int64
    rlib.rattle_piecewise_predict_f64.argtypes = [ctypes.c_double] * 5
    rlib.rattle_piecewise_predict_f64.restype = ctypes.c_double
    rlib.rattle_choose_boundary_device.argtypes = [ctypes.c_uint64] * 6 + [ctypes.c_double, ctypes.c_double]
    rlib.rattle_choose_boundary_device.restype = ctypes.c_int64

    cu = CudaDriver(cubin_path)
    print(f"GPU: {cu.dev_name} sm_{cu.sm_cap} free={cu.vram_free/(1024**2):.1f} MiB / {cu.vram_total/(1024**2):.1f} MiB", flush=True)

    rows = {}
    parity = []
    REPS = 15
    WARMUP = 5

    for n in SIZES:
        nbytes = n * 4
        p0, g0, m0, v0 = make_fixture(n)
        ref_p, ref_m, ref_v = ref_numpy_adamw(p0.copy(), g0, m0.copy(), v0.copy())

        # 1. CPU Rattle AVX2 parity + timing
        pc, mc, vc = p0.copy(), m0.copy(), v0.copy()
        rc = rlib.rattle_adamw_cpu_f32(
            pc.ctypes.data, n, g0.ctypes.data, n, mc.ctypes.data, n, vc.ctypes.data, n,
            n, float(LR), float(WD_FACTOR), float(B1), float(ONE_M_B1),
            float(B2), float(ONE_M_B2), float(INV_BC1), float(INV_BC2), float(EPS),
        )
        assert rc == 0
        cpu_bit_exact = bool(
            np.array_equal(pc.view(np.uint32), ref_p.view(np.uint32))
            and np.array_equal(mc.view(np.uint32), ref_m.view(np.uint32))
            and np.array_equal(vc.view(np.uint32), ref_v.view(np.uint32))
        )
        cpu_max_err = float(max(np.max(np.abs(pc - ref_p)), np.max(np.abs(mc - ref_m)), np.max(np.abs(vc - ref_v))))

        # Warmup + time CPU Rattle
        for _ in range(WARMUP):
            rlib.rattle_adamw_cpu_f32(
                pc.ctypes.data, n, g0.ctypes.data, n, mc.ctypes.data, n, vc.ctypes.data, n,
                n, float(LR), float(WD_FACTOR), float(B1), float(ONE_M_B1),
                float(B2), float(ONE_M_B2), float(INV_BC1), float(INV_BC2), float(EPS),
            )
        t_cpu = []
        for _ in range(REPS):
            t0 = time.perf_counter_ns()
            rlib.rattle_adamw_cpu_f32(
                pc.ctypes.data, n, g0.ctypes.data, n, mc.ctypes.data, n, vc.ctypes.data, n,
                n, float(LR), float(WD_FACTOR), float(B1), float(ONE_M_B1),
                float(B2), float(ONE_M_B2), float(INV_BC1), float(INV_BC2), float(EPS),
            )
            t_cpu.append(time.perf_counter_ns() - t0)

        # Allocate GPU buffers outside timed regions
        dp = cu.alloc_dev(nbytes); dg = cu.alloc_dev(nbytes)
        dm = cu.alloc_dev(nbytes); dv = cu.alloc_dev(nbytes)

        # Parity check GPU Rattle sm_75
        cu.htod(dp, p0.ctypes.data, nbytes); cu.htod(dg, g0.ctypes.data, nbytes)
        cu.htod(dm, m0.ctypes.data, nbytes); cu.htod(dv, v0.ctypes.data, nbytes)
        cu.launch(dp, dg, dm, dv, n)
        gp_out = np.empty(n, dtype=np.float32)
        gm_out = np.empty(n, dtype=np.float32)
        gv_out = np.empty(n, dtype=np.float32)
        cu.dtoh(gp_out.ctypes.data, dp, nbytes)
        cu.dtoh(gm_out.ctypes.data, dm, nbytes)
        cu.dtoh(gv_out.ctypes.data, dv, nbytes)
        cu.sync()

        gpu_bit_exact_cpu = bool(
            np.array_equal(gp_out.view(np.uint32), ref_p.view(np.uint32))
            and np.array_equal(gm_out.view(np.uint32), ref_m.view(np.uint32))
            and np.array_equal(gv_out.view(np.uint32), ref_v.view(np.uint32))
        )
        gpu_max_err = float(max(np.max(np.abs(gp_out - ref_p)), np.max(np.abs(gm_out - ref_m)), np.max(np.abs(gv_out - ref_v))))
        assert cpu_max_err == 0.0 or cpu_max_err < 1e-6, f"CPU parity fail at n={n}: {cpu_max_err}"
        assert gpu_max_err == 0.0 or gpu_max_err < 1e-6, f"GPU parity fail at n={n}: {gpu_max_err}"
        parity.append({
            "n": n, "cpu_bit_exact": cpu_bit_exact, "cpu_max_abs_err": cpu_max_err,
            "gpu_bit_exact": gpu_bit_exact_cpu, "gpu_max_abs_err": gpu_max_err,
        })

        # 2. GPU Resident (kernel + host sync wall time & CUDA event kernel time)
        for _ in range(WARMUP):
            cu.launch(dp, dg, dm, dv, n)
        cu.sync()
        t_res_wall = []
        t_res_ev = []
        for _ in range(REPS):
            t0 = time.perf_counter_ns()
            cu._chk(cu.cu.cuEventRecord(cu.ev0, cu.stream), "ev0")
            cu.launch(dp, dg, dm, dv, n)
            cu._chk(cu.cu.cuEventRecord(cu.ev1, cu.stream), "ev1")
            cu.sync()
            t_res_wall.append(time.perf_counter_ns() - t0)
            t_res_ev.append(cu.event_ms() * 1e6)

        # 3. GPU Pageable Transfer-Inclusive (4 H2D + launch + 3 D2H + sync)
        pp_h, pg_h, pm_h, pv_h = p0.copy(), g0.copy(), m0.copy(), v0.copy()
        for _ in range(WARMUP):
            cu.htod(dp, pp_h.ctypes.data, nbytes); cu.htod(dg, pg_h.ctypes.data, nbytes)
            cu.htod(dm, pm_h.ctypes.data, nbytes); cu.htod(dv, pv_h.ctypes.data, nbytes)
            cu.launch(dp, dg, dm, dv, n)
            cu.dtoh(pp_h.ctypes.data, dp, nbytes); cu.dtoh(pm_h.ctypes.data, dm, nbytes); cu.dtoh(pv_h.ctypes.data, dv, nbytes)
            cu.sync()
        t_page = []
        for _ in range(REPS):
            t0 = time.perf_counter_ns()
            cu.htod(dp, pp_h.ctypes.data, nbytes); cu.htod(dg, pg_h.ctypes.data, nbytes)
            cu.htod(dm, pm_h.ctypes.data, nbytes); cu.htod(dv, pv_h.ctypes.data, nbytes)
            cu.launch(dp, dg, dm, dv, n)
            cu.dtoh(pp_h.ctypes.data, dp, nbytes); cu.dtoh(pm_h.ctypes.data, dm, nbytes); cu.dtoh(pv_h.ctypes.data, dv, nbytes)
            cu.sync()
            t_page.append(time.perf_counter_ns() - t0)

        # 4. GPU Pinned DMA Transfer-Inclusive (cuMemAllocHost)
        hp = cu.alloc_pinned(nbytes); hg = cu.alloc_pinned(nbytes)
        hm = cu.alloc_pinned(nbytes); hv = cu.alloc_pinned(nbytes)
        ctypes.memmove(hp, p0.ctypes.data, nbytes); ctypes.memmove(hg, g0.ctypes.data, nbytes)
        ctypes.memmove(hm, m0.ctypes.data, nbytes); ctypes.memmove(hv, v0.ctypes.data, nbytes)
        for _ in range(WARMUP):
            cu.htod(dp, hp.value, nbytes); cu.htod(dg, hg.value, nbytes)
            cu.htod(dm, hm.value, nbytes); cu.htod(dv, hv.value, nbytes)
            cu.launch(dp, dg, dm, dv, n)
            cu.dtoh(hp.value, dp, nbytes); cu.dtoh(hm.value, dm, nbytes); cu.dtoh(hv.value, dv, nbytes)
            cu.sync()
        t_pin = []
        for _ in range(REPS):
            t0 = time.perf_counter_ns()
            cu.htod(dp, hp.value, nbytes); cu.htod(dg, hg.value, nbytes)
            cu.htod(dm, hm.value, nbytes); cu.htod(dv, hv.value, nbytes)
            cu.launch(dp, dg, dm, dv, n)
            cu.dtoh(hp.value, dp, nbytes); cu.dtoh(hm.value, dm, nbytes); cu.dtoh(hv.value, dv, nbytes)
            cu.sync()
            t_pin.append(time.perf_counter_ns() - t0)

        cu.free_pinned(hp); cu.free_pinned(hg); cu.free_pinned(hm); cu.free_pinned(hv)
        cu.free_dev(dp); cu.free_dev(dg); cu.free_dev(dm); cu.free_dev(dv)

        rows[n] = {
            "n": n,
            "state_bytes": n * 16,
            "split": "train" if n in TRAIN_SIZES else "withheld",
            "cpu_rattle_avx2_ns": round(statistics.median(t_cpu), 1),
            "gpu_rattle_resident_wall_ns": round(statistics.median(t_res_wall), 1),
            "gpu_rattle_resident_event_ns": round(statistics.median(t_res_ev), 1),
            "gpu_rattle_pinned_xfer_ns": round(statistics.median(t_pin), 1),
            "gpu_rattle_pageable_xfer_ns": round(statistics.median(t_page), 1),
        }
        print(
            f"N={n:>8d} ({rows[n]['split']:>8s}) | CPU={rows[n]['cpu_rattle_avx2_ns']/1e3:8.2f}us | "
            f"GPU_res={rows[n]['gpu_rattle_resident_wall_ns']/1e3:7.2f}us | "
            f"GPU_pin={rows[n]['gpu_rattle_pinned_xfer_ns']/1e3:8.2f}us | "
            f"GPU_page={rows[n]['gpu_rattle_pageable_xfer_ns']/1e3:8.2f}us | exact={cpu_bit_exact}/{gpu_bit_exact_cpu}",
            flush=True,
        )

    # Fit all 4 boundary models strictly on TRAIN_SIZES and evaluate on WITHHELD_SIZES
    modes = [
        "cpu_rattle_avx2_ns",
        "gpu_rattle_resident_wall_ns",
        "gpu_rattle_pinned_xfer_ns",
        "gpu_rattle_pageable_xfer_ns",
    ]
    fits = {}
    for mode in modes:
        y_tr = [rows[n][mode] for n in TRAIN_SIZES]
        y_ho = [rows[n][mode] for n in WITHHELD_SIZES]
        models = {
            "ols_linear": fit_ols_linear(TRAIN_SIZES, y_tr),
            "rel_wls_linear": fit_wls_linear_nonneg(TRAIN_SIZES, y_tr),
            "piecewise_knee": fit_piecewise_knee(TRAIN_SIZES, y_tr),
            "nonlinear_power_floor": fit_nonlinear_power_floor(TRAIN_SIZES, y_tr),
        }
        mode_res = {}
        for mname, m in models.items():
            mode_res[mname] = {
                "params": m,
                "train": metrics_on_split(m, TRAIN_SIZES, y_tr, rlib),
                "withheld": metrics_on_split(m, WITHHELD_SIZES, y_ho, rlib),
            }
        # Pick best model on TRAIN relative MSE (without peeking at withheld!)
        best_train = min(models.keys(), key=lambda k: mode_res[k]["train"]["mape_pct"])
        best_withheld = min(models.keys(), key=lambda k: mode_res[k]["withheld"]["mape_pct"])
        fits[mode] = {
            "models": mode_res,
            "best_by_train_mape": best_train,
            "best_by_withheld_mape": best_withheld,
        }

    # Evaluate Rattle hardware-aware selector decisions on WITHHELD_SIZES for CPU vs each GPU mode
    selector_eval = {}
    vram_reserve = 1024 * 1024 * 1024  # 1 GiB reserve
    for gpu_mode in ["gpu_rattle_resident_wall_ns", "gpu_rattle_pinned_xfer_ns", "gpu_rattle_pageable_xfer_ns"]:
        per_model = {}
        for mname in ["ols_linear", "rel_wls_linear", "piecewise_knee", "nonlinear_power_floor"]:
            mc = fits["cpu_rattle_avx2_ns"]["models"][mname]["params"]
            mg = fits[gpu_mode]["models"][mname]["params"]
            correct = 0
            total_oracle = 0.0
            total_chosen = 0.0
            decisions = []
            for n in WITHHELD_SIZES:
                pred_c = eval_model(mc, n, rlib)
                pred_g = eval_model(mg, n, rlib)
                dev_choice = int(rlib.rattle_choose_boundary_device(
                    n, 16, cu.vram_free, vram_reserve, cu.sm_cap, 75, pred_c, pred_g
                ))
                act_c = rows[n]["cpu_rattle_avx2_ns"]
                act_g = rows[n][gpu_mode]
                oracle = 1 if act_g < act_c else 0
                if dev_choice == oracle:
                    correct += 1
                total_oracle += min(act_c, act_g)
                total_chosen += act_g if dev_choice == 1 else act_c
                decisions.append({
                    "n": n, "pred_cpu_ns": round(pred_c, 1), "pred_gpu_ns": round(pred_g, 1),
                    "actual_cpu_ns": act_c, "actual_gpu_ns": act_g,
                    "chosen": "GPU" if dev_choice == 1 else "CPU",
                    "oracle": "GPU" if oracle == 1 else "CPU",
                    "match": dev_choice == oracle,
                })
            # Also find empirical and model-predicted crossover N* over [256..4194304]
            pred_xover = None
            for k in range(256, 4194305, 256):
                if eval_model(mg, k, rlib) < eval_model(mc, k, rlib):
                    pred_xover = k
                    break
            per_model[mname] = {
                "withheld_accuracy": f"{correct}/{len(WITHHELD_SIZES)}",
                "correct": correct,
                "regret_pct": round(100.0 * (total_chosen - total_oracle) / total_oracle, 3),
                "predicted_breakeven_n": pred_xover,
                "decisions": decisions,
            }
        # Empirical crossover on measured grid
        emp_xover = next((n for n in SIZES if rows[n][gpu_mode] < rows[n]["cpu_rattle_avx2_ns"]), None)
        selector_eval[gpu_mode] = {
            "empirical_first_gpu_win_n": emp_xover,
            "by_model": per_model,
        }

    out = {
        "device": {
            "gpu": cu.dev_name,
            "sm_cap": cu.sm_cap,
            "vram_free_mib": round(cu.vram_free / (1024 ** 2), 2),
            "vram_total_mib": round(cu.vram_total / (1024 ** 2), 2),
            "ptx_sha256": sha256_file(ptx_path),
            "cubin_sha256": sha256_file(cubin_path),
            "ptxas_log": ptxas_log,
        },
        "train_sizes": TRAIN_SIZES,
        "withheld_sizes": WITHHELD_SIZES,
        "reps_per_size": REPS,
        "parity": parity,
        "all_cpu_bit_exact": all(x["cpu_bit_exact"] for x in parity),
        "all_gpu_bit_exact": all(x["gpu_bit_exact"] for x in parity),
        "measurements": [rows[n] for n in SIZES],
        "model_fits": fits,
        "selector_eval": selector_eval,
    }
    cu.close()
    (root / "GPU-BOUNDARY-MEASURED.json").write_text(json.dumps(out, indent=2) + "\n")
    print("GPU_BOUNDARY_CALIBRATION_OK", flush=True)

if __name__ == "__main__":
    main()
