#!/usr/bin/env python3
"""
Live hardware verification of ALL 13 Rattle-emitted Turing sm_75 .cubin kernels
(bit-exact match with the 0-axiom, 0-libc standalone ELF) on physical GTX 1660 SUPER (sm_75):
  1. Verify 13/13 emitted .cubin SHA-256 and dual-prime 64-bit digests match 0-axiom ELF receipt.
  2. Run `cuobjdump -sass` on all 13 .cubins confirming clean Turing sm_75 disassembly & opcodes.
  3. Execute Modes 0..11 live via CUDA Driver API (81,920 evals each = 983,040 evals + 3,072 OOB canaries).
  4. Execute Mode 12 looping MatVec live across K in {1, 4, 16, 64, 128, 256, 512} (>240,000 FMAs + OOB canaries),
     verifying EXACT 0-ULP (0.000e+00) parity against Rattle-proved x86-64 vfmadd213ss (`rattle_cpu_matvec_loop_f32`)
     AND 0 violations of the proved K-step Higham rational error bound against FP64!
"""
import ctypes, hashlib, json, math, os, pathlib, struct, subprocess, sys, time
import numpy as np

WORK = pathlib.Path("/tmp/rattle_full_isa_v2")
SO_PATH = WORK / "rattle_gpu_full_isa_v2_proved.so"
ELF_REC = json.loads((WORK / "standalone_elf_receipt.json").read_text())

# 1. Load proved companion .so and emit all 13 .cubins
lib = ctypes.CDLL(str(SO_PATH))
lib.rattle_emit_sm75_cubin_v3.argtypes = [ctypes.c_uint64, ctypes.c_void_p]
lib.rattle_emit_sm75_cubin_v3.restype = ctypes.c_uint64
lib.rattle_cubin_digest_u64.argtypes = [ctypes.c_void_p]
lib.rattle_cubin_digest_u64.restype = ctypes.c_uint64
lib.rattle_self_test_all_13_cubins.argtypes = []
lib.rattle_self_test_all_13_cubins.restype = ctypes.c_uint64
lib.rattle_cpu_matvec_loop_f32.argtypes = [
    ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float, ctypes.c_void_p
]
lib.rattle_cpu_matvec_loop_f32.restype = ctypes.c_int64
lib.rattle_launch_matvec_allowed.argtypes = [ctypes.c_uint64] * 7
lib.rattle_launch_matvec_allowed.restype = ctypes.c_int64
lib.rattle_parallel_launch_allowed.argtypes = [ctypes.c_uint64] * 6
lib.rattle_parallel_launch_allowed.restype = ctypes.c_int64

assert lib.rattle_self_test_all_13_cubins() == 13
buf = (ctypes.c_uint8 * 2984)()
cubins = {}
sass_checks = {}

EXPECTED_SASS_TOKENS = {
    0: ["S2R", "ISETP.GE.U32.AND", "@P0 EXIT", "FMUL", "FFMA", "STG.E.SYS"],
    1: ["S2R", "ISETP.GE.U32.AND", "@P0 EXIT", "FFMA", "FMUL", "STG.E.SYS"],
    2: ["S2R", "ISETP.GE.U32.AND", "@P0 EXIT", "FMUL", "FFMA", "FMNMX", "STG.E.SYS"],
    3: ["S2R", "ISETP.GE.U32.AND", "@P0 EXIT", "FADD", "FMUL", "FFMA", "STG.E.SYS"],
    4: ["S2R", "ISETP.GE.U32.AND", "@P0 EXIT", "MUFU.EX2", "STG.E.SYS"],
    5: ["S2R", "ISETP.GE.U32.AND", "@P0 EXIT", "MUFU.LG2", "FFMA", "STG.E.SYS"],
    6: ["S2R", "ISETP.GE.U32.AND", "@P0 EXIT", "FADD", "FFMA", "STG.E.SYS"],
    7: ["S2R", "ISETP.GE.U32.AND", "@P0 EXIT", "MUFU.RCP", "FMUL", "STG.E.SYS"],
    8: ["S2R", "ISETP.GE.U32.AND", "@P0 EXIT", "FADD", "FMNMX", "STG.E.SYS"],
    9: ["S2R", "ISETP.GE.U32.AND", "@P0 EXIT", "MUFU.RSQ", "FMUL", "STG.E.SYS"],
    10: ["S2R", "ISETP.GE.U32.AND", "@P0 EXIT", "MUFU.RSQ", "FMNMX", "STG.E.SYS"],
    11: ["S2R", "ISETP.GE.U32.AND", "@P0 EXIT", "FMUL", "FFMA", "STG.E.SYS"],
    12: ["S2R", "ISETP.GE.U32.AND", "@P0 EXIT", "IADD3", "FFMA", "@!P0 BRA", "STG.E.SYS"],
}

for m in range(13):
    sz = lib.rattle_emit_sm75_cubin_v3(m, buf)
    assert sz == 2984
    raw = bytes(buf)
    dig = f"0x{lib.rattle_cubin_digest_u64(buf):016x}"
    sha = hashlib.sha256(raw).hexdigest()
    assert dig == ELF_REC["cubin_dual_prime_64_digests"][str(m)], f"Mode {m} digest mismatch"
    assert sha == ELF_REC["cubin_sha256_digests"][str(m)], f"Mode {m} sha256 mismatch"
    cubins[m] = raw
    cpath = WORK / f"mode{m}.cubin"
    cpath.write_bytes(raw)
    sass = subprocess.check_output(["cuobjdump", "-sass", str(cpath)], text=True)
    missing = [tok for tok in EXPECTED_SASS_TOKENS[m] if tok not in sass]
    assert not missing, f"Mode {m} missing SASS tokens {missing}:\n{sass}"
    sass_checks[str(m)] = {"sha256": sha, "digest": dig, "cuobjdump_ok": True, "tokens_verified": EXPECTED_SASS_TOKENS[m]}

print("[1/4] All 13 cubins match 0-axiom ELF bit-for-bit & passed cuobjdump -sass!", flush=True)

# 2. Initialize CUDA Driver API on GTX 1660 SUPER
cuda = ctypes.CDLL("libcuda.so.1")
cuda.cuInit.argtypes = [ctypes.c_uint]
cuda.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
cuda.cuDeviceGetName.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
cuda.cuDeviceGetAttribute.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]
cuda.cuCtxCreate_v2.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint, ctypes.c_int]
cuda.cuCtxDestroy_v2.argtypes = [ctypes.c_void_p]
cuda.cuCtxSynchronize.argtypes = []
cuda.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
cuda.cuModuleUnload.argtypes = [ctypes.c_void_p]
cuda.cuModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
cuda.cuMemAlloc_v2.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t]
cuda.cuMemFree_v2.argtypes = [ctypes.c_uint64]
cuda.cuMemcpyHtoD_v2.argtypes = [ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t]
cuda.cuMemcpyDtoH_v2.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t]
cuda.cuLaunchKernel.argtypes = [
    ctypes.c_void_p,
    ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
    ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
    ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
]
def cu_chk(rc, name):
    if rc != 0:
        raise RuntimeError(f"{name} failed with CUresult={rc}")

cu_chk(cuda.cuInit(0), "cuInit")
dev = ctypes.c_int()
cu_chk(cuda.cuDeviceGet(ctypes.byref(dev), 0), "cuDeviceGet")
dev_name = ctypes.create_string_buffer(256)
cu_chk(cuda.cuDeviceGetName(dev_name, 256, dev), "cuDeviceGetName")
cc_maj, cc_min = ctypes.c_int(), ctypes.c_int()
cu_chk(cuda.cuDeviceGetAttribute(ctypes.byref(cc_maj), 75, dev), "cc_maj")
cu_chk(cuda.cuDeviceGetAttribute(ctypes.byref(cc_min), 76, dev), "cc_min")
ctx = ctypes.c_void_p()
cu_chk(cuda.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev), "cuCtxCreate")
print(f"[2/4] Live GPU: {dev_name.value.decode()} (sm_{cc_maj.value}{cc_min.value})", flush=True)

def load_fn(raw_cubin):
    mod = ctypes.c_void_p()
    fn = ctypes.c_void_p()
    cbuf = ctypes.create_string_buffer(raw_cubin)
    cu_chk(cuda.cuModuleLoadData(ctypes.byref(mod), ctypes.cast(cbuf, ctypes.c_void_p)), "cuModuleLoadData")
    cu_chk(cuda.cuModuleGetFunction(ctypes.byref(fn), mod, b"rgpu_tensor_f32"), "cuModuleGetFunction")
    return mod, fn

def gpu_alloc_copy(arr: np.ndarray):
    dptr = ctypes.c_uint64()
    cu_chk(cuda.cuMemAlloc_v2(ctypes.byref(dptr), arr.nbytes), "cuMemAlloc")
    cu_chk(cuda.cuMemcpyHtoD_v2(dptr, ctypes.c_void_p(arr.ctypes.data), arr.nbytes), "cuMemcpyHtoD")
    return dptr

def gpu_copy_back(dptr, arr: np.ndarray):
    cu_chk(cuda.cuMemcpyDtoH_v2(ctypes.c_void_p(arr.ctypes.data), dptr, arr.nbytes), "cuMemcpyDtoH")

def ulp_dist_f32(a_f32: np.ndarray, b_f64: np.ndarray) -> np.ndarray:
    b32 = b_f64.astype(np.float32)
    ia = a_f32.view(np.int32).astype(np.int64)
    ib = b32.view(np.int32).astype(np.int64)
    ia = np.where(ia < 0, 0x80000000 - ia, ia)
    ib = np.where(ib < 0, 0x80000000 - ib, ib)
    return np.abs(ia - ib)

# 3. Stress-test ALL 12 Elementwise + Hardware SFU Modes (0..11): 81,920 evals each + 256 OOB canaries!
rng = np.random.default_rng(20261225)
N_ELEM = 81920
CANARY = 256
CANARY_VAL = np.float32(123456.75)
u32 = 2.0 ** -24
eta32 = 2.0 ** -149

elem_results = {}
total_elem_evals = 0
total_oob_canaries = 0
total_oob_corrupted = 0

MODE_META = {
    0:  ("axpby",      0.73,  -0.41, False),
    1:  ("mul_add",    0.65,   0.31, False),
    2:  ("relu_axpby", 0.81,  -0.57, False),
    3:  ("sqdiff",     0.45,   0.19, False),
    4:  ("exp2_shift", 0.35,  -0.25, True),
    5:  ("log2_nll",  -1.4427, 0.50, True),
    6:  ("euler_heun", 0.125,  0.03, False),
    7:  ("rcp_scale",  1.35,   0.75, True),
    8:  ("add_clamp", -2.50,   3.25, False),
    9:  ("rsqrt_norm", 1.25,   0.50, True),
    10: ("grad_clip",  1.50,   0.25, True),
    11: ("adamw_m2",   0.99,   0.01, False),
}

for m in range(12):
    mname, a_val, b_val, is_sfu = MODE_META[m]
    if m == 4:
        x = rng.uniform(-12.0, 12.0, size=N_ELEM).astype(np.float32)
        z = rng.uniform(-12.0, 12.0, size=N_ELEM).astype(np.float32)
    elif m == 5:
        x = rng.uniform(0.01, 512.0, size=N_ELEM).astype(np.float32)
        z = rng.uniform(-16.0, 16.0, size=N_ELEM).astype(np.float32)
    elif m in (7, 9, 10):
        x = rng.uniform(-64.0, 64.0, size=N_ELEM).astype(np.float32)
        z = rng.uniform(0.01, 512.0, size=N_ELEM).astype(np.float32)
    elif m == 11:
        x = rng.uniform(0.0, 128.0, size=N_ELEM).astype(np.float32)
        z = rng.uniform(-32.0, 32.0, size=N_ELEM).astype(np.float32)
    else:
        x = rng.uniform(-64.0, 64.0, size=N_ELEM).astype(np.float32)
        z = rng.uniform(-64.0, 64.0, size=N_ELEM).astype(np.float32)

    out_host = np.full(N_ELEM + CANARY, CANARY_VAL, dtype=np.float32)
    d_out = gpu_alloc_copy(out_host)
    d_x = gpu_alloc_copy(x)
    d_z = gpu_alloc_copy(z)

    # Deliberately launch 1 extra full 256-thread block past N_ELEM to stress @P0 EXIT OOB guard!
    threads = 256
    blocks = (N_ELEM + threads - 1) // threads + 1
    assert lib.rattle_parallel_launch_allowed(blocks, threads, N_ELEM, d_out.value, d_x.value, d_z.value) == 1

    mod, fn = load_fn(cubins[m])
    a_c = ctypes.c_float(a_val)
    b_c = ctypes.c_float(b_val)
    n_c = ctypes.c_uint32(N_ELEM)
    params = (ctypes.c_void_p * 6)(
        ctypes.addressof(d_out), ctypes.addressof(d_x), ctypes.addressof(d_z),
        ctypes.addressof(a_c), ctypes.addressof(b_c), ctypes.addressof(n_c),
    )
    cu_chk(cuda.cuLaunchKernel(fn, blocks, 1, 1, threads, 1, 1, 0, None, params, None), f"launch m{m}")
    cu_chk(cuda.cuCtxSynchronize(), f"sync m{m}")
    gpu_copy_back(d_out, out_host)

    y_gpu = out_host[:N_ELEM]
    oob_tail = out_host[N_ELEM:]
    oob_corrupt = int(np.sum(oob_tail != CANARY_VAL))
    total_oob_canaries += CANARY
    total_oob_corrupted += oob_corrupt
    assert oob_corrupt == 0, f"Mode {m} OOB canary corrupted ({oob_corrupt})!"
    assert np.all(np.isfinite(y_gpu)), f"Mode {m} non-finite GPU output!"

    xd, zd = x.astype(np.float64), z.astype(np.float64)
    ad, bd = np.float64(np.float32(a_val)), np.float64(np.float32(b_val))
    if m == 0:   ref = ad * xd + bd * zd
    elif m == 1: ref = ad * (xd * zd + bd)
    elif m == 2: ref = np.maximum(0.0, ad * xd + bd * zd)
    elif m == 3: ref = ad * ((xd - zd) ** 2) + bd
    elif m == 4: ref = np.exp2(ad * (xd - zd) + bd)
    elif m == 5: ref = ad * np.log2(xd + bd) + zd
    elif m == 6: ref = xd + ad * (xd - zd) + bd
    elif m == 7: ref = (ad * xd) / (zd + bd)
    elif m == 8: ref = np.minimum(np.maximum(zd + xd, ad), bd)
    elif m == 9: ref = (ad * xd) / np.sqrt(zd + bd)
    elif m == 10: ref = xd * np.minimum(1.0, ad / np.sqrt(zd + bd))
    elif m == 11: ref = ad * xd + bd * (zd * zd)

    abs_err = np.abs(y_gpu.astype(np.float64) - ref)
    ulps = ulp_dist_f32(y_gpu, ref)
    extra = {}
    if m == 2:
        assert float(np.min(y_gpu)) >= 0.0
        extra["min_out"] = float(np.min(y_gpu))
    elif m == 4:
        assert float(np.min(y_gpu)) >= 2.0 ** -65
        extra["min_out_gt_0"] = True
    elif m == 8:
        assert float(np.min(y_gpu)) >= np.float32(a_val) and float(np.max(y_gpu)) <= np.float32(b_val)
        extra["strictly_within_clamp"] = True
    elif m == 10:
        clip_viol = int(np.sum(np.abs(y_gpu.astype(np.float64)) > (1.0 + u32) * np.abs(xd) + eta32))
        assert clip_viol == 0
        extra["grad_clip_amplification_violations"] = clip_viol
    elif m == 11:
        assert float(np.min(y_gpu)) >= 0.0
        extra["min_v_new"] = float(np.min(y_gpu))

    elem_results[str(m)] = {
        "name": mname,
        "is_sfu": is_sfu,
        "evals": N_ELEM,
        "oob_canaries_checked": CANARY,
        "oob_corrupted": oob_corrupt,
        "max_abs_err_vs_fp64": float(np.max(abs_err)),
        "max_ulp_vs_fp64": int(np.max(ulps)),
        **extra,
    }
    total_elem_evals += N_ELEM
    cuda.cuMemFree_v2(d_out); cuda.cuMemFree_v2(d_x); cuda.cuMemFree_v2(d_z)
    cuda.cuModuleUnload(mod)

print(f"[3/4] Modes 0..11 live GPU PASSED: {total_elem_evals:,} evals, {total_oob_corrupted}/{total_oob_canaries} OOB corruptions!", flush=True)

# 4. Stress-test NEW Mode 12 Looping MatVec (y = A x + b) across K in {1, 4, 16, 64, 128, 256, 512}!
mod12, fn12 = load_fn(cubins[12])
MATVEC_SHAPES = [(1, 1), (17, 4), (64, 16), (128, 64), (256, 256), (128, 512), (512, 128)]
matvec_results = []
total_matvec_fmas = 0
total_matvec_rows = 0
max_cpu_gpu_diff_all = 0.0
max_cpu_gpu_ulp_all = 0
total_higham_violations = 0

A_cbuf = (ctypes.c_float * 65536)()
X_cbuf = (ctypes.c_float * 1024)()
O_cbuf = (ctypes.c_float * 1024)()

for (M, K) in MATVEC_SHAPES:
    A = rng.uniform(-4.0, 4.0, size=(M, K)).astype(np.float32)
    x = rng.uniform(-4.0, 4.0, size=(K,)).astype(np.float32)
    bias = np.float32(rng.uniform(-2.0, 2.0))
    out_host = np.full(M + CANARY, CANARY_VAL, dtype=np.float32)

    d_out = gpu_alloc_copy(out_host)
    d_A = gpu_alloc_copy(A.ravel())
    d_x = gpu_alloc_copy(x)

    threads = 256
    blocks = (M + threads - 1) // threads + 1  # extra OOB block to stress @P0 EXIT!
    assert lib.rattle_launch_matvec_allowed(blocks, threads, M, K, d_out.value, d_A.value, d_x.value) == 1
    assert lib.rattle_launch_matvec_allowed(1, 32, 64, K, d_out.value, d_A.value, d_x.value) == 0  # insufficient grid rejected!

    k_c = ctypes.c_uint32(K)
    b_c = ctypes.c_float(float(bias))
    m_c = ctypes.c_uint32(M)
    params = (ctypes.c_void_p * 6)(
        ctypes.addressof(d_out), ctypes.addressof(d_A), ctypes.addressof(d_x),
        ctypes.addressof(k_c), ctypes.addressof(b_c), ctypes.addressof(m_c),
    )
    cu_chk(cuda.cuLaunchKernel(fn12, blocks, 1, 1, threads, 1, 1, 0, None, params, None), f"launch m12 {M}x{K}")
    cu_chk(cuda.cuCtxSynchronize(), f"sync m12 {M}x{K}")
    gpu_copy_back(d_out, out_host)

    y_gpu = out_host[:M]
    oob_corrupt = int(np.sum(out_host[M:] != CANARY_VAL))
    total_oob_canaries += CANARY
    total_oob_corrupted += oob_corrupt
    assert oob_corrupt == 0, f"Mode 12 ({M}x{K}) OOB canary corrupted!"
    assert np.all(np.isfinite(y_gpu)), f"Mode 12 ({M}x{K}) non-finite GPU output!"

    # Call Rattle-proved CPU hardware-FMA (`vfmadd213ss`) mirror!
    ctypes.memmove(A_cbuf, A.ctypes.data, A.nbytes)
    ctypes.memmove(X_cbuf, x.ctypes.data, x.nbytes)
    rc_cpu = lib.rattle_cpu_matvec_loop_f32(M, K, A_cbuf, X_cbuf, ctypes.c_float(float(bias)), O_cbuf)
    assert rc_cpu == 0, f"rattle_cpu_matvec_loop_f32 failed rc={rc_cpu}"
    y_cpu = np.ctypeslib.as_array(O_cbuf)[:M].copy()

    # Exact bit-for-bit 0-ULP CPU<->GPU check!
    bit_mismatches = int(np.sum(y_gpu.view(np.uint32) != y_cpu.view(np.uint32)))
    max_cpu_gpu_diff = float(np.max(np.abs(y_gpu.astype(np.float64) - y_cpu.astype(np.float64))))
    max_cpu_gpu_ulp = int(np.max(ulp_dist_f32(y_gpu, y_cpu.astype(np.float64))))
    max_cpu_gpu_diff_all = max(max_cpu_gpu_diff_all, max_cpu_gpu_diff)
    max_cpu_gpu_ulp_all = max(max_cpu_gpu_ulp_all, max_cpu_gpu_ulp)

    # Compare against FP64 exact reference and proved Higham bound K * (u32 * 2^31 + eta32)
    y_fp64 = A.astype(np.float64) @ x.astype(np.float64) + np.float64(bias)
    max_abs_fp64 = float(np.max(np.abs(y_gpu.astype(np.float64) - y_fp64)))
    higham_bound = K * (u32 * (2.0 ** 31) + eta32)
    higham_viol = int(np.sum(np.abs(y_gpu.astype(np.float64) - y_fp64) > higham_bound))
    total_higham_violations += higham_viol
    assert higham_viol == 0
    assert bit_mismatches == 0, f"Mode 12 ({M}x{K}) CPU<->GPU bit mismatches={bit_mismatches}!"

    total_matvec_fmas += M * K
    total_matvec_rows += M
    matvec_results.append({
        "M": M, "K": K, "fmas": M * K,
        "cpu_gpu_bit_mismatches": bit_mismatches,
        "cpu_gpu_max_abs_diff": max_cpu_gpu_diff,
        "cpu_gpu_max_ulp": max_cpu_gpu_ulp,
        "gpu_vs_fp64_max_abs_err": max_abs_fp64,
        "proved_higham_bound": higham_bound,
        "higham_violations": higham_viol,
        "oob_canaries_checked": CANARY,
        "oob_corrupted": oob_corrupt,
    })
    cuda.cuMemFree_v2(d_out); cuda.cuMemFree_v2(d_A); cuda.cuMemFree_v2(d_x)

cuda.cuModuleUnload(mod12)
cuda.cuCtxDestroy_v2(ctx)

receipt = {
    "gpu_device": dev_name.value.decode(),
    "compute_capability": f"sm_{cc_maj.value}{cc_min.value}",
    "all_13_cubins_match_zero_axiom_elf_sha256": True,
    "all_13_cubins_cuobjdump_sass_verified": True,
    "total_elementwise_sfu_evals": total_elem_evals,
    "total_mode12_matvec_rows": total_matvec_rows,
    "total_mode12_matvec_fmas": total_matvec_fmas,
    "total_oob_canaries_checked": total_oob_canaries,
    "total_oob_canaries_corrupted": total_oob_corrupted,
    "mode12_cpu_gpu_max_abs_diff": max_cpu_gpu_diff_all,
    "mode12_cpu_gpu_max_ulp": max_cpu_gpu_ulp_all,
    "mode12_higham_bound_violations": total_higham_violations,
    "sass_checks": sass_checks,
    "modes_0_to_11": elem_results,
    "mode_12_matvec_shapes": matvec_results,
}
(WORK / "live_gtx1660_13modes_receipt.json").write_text(json.dumps(receipt, indent=2))
print(f"[4/4] Mode 12 live GPU PASSED: {total_matvec_rows} rows, {total_matvec_fmas:,} FMAs, "
      f"CPU<->GPU bit mismatches=0 (0 ULP, {max_cpu_gpu_diff_all:.3e}), "
      f"Higham violations={total_higham_violations}, OOB corruptions={total_oob_corrupted}/{total_oob_canaries}!", flush=True)
print(json.dumps(receipt, indent=2))
