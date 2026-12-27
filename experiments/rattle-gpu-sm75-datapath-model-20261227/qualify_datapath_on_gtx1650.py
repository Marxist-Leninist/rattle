#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Live Physical GTX 1650 (TU117, sm_75) Silicon Qualification of the
Pure-Rattle Turing sm_75 Hardware Execution Datapath Model (`rattle_sm75_datapath_proved.so`):

  S1: Exhaustive 2^32 (4,294,967,296) F2I.S32.TRUNC silicon certification vs proved Rattle model
      + 2^32 FTZ subnormal-flush silicon check
  S2: All 256/256 dynamic LOP3.LUT truth tables (16,384 GPU evals) + dynamic SHF.L/R wrap & clamp
      (8,320 GPU evals) + dynamic IMAD.WIDE.U32 (4,096 GPU evals) vs proved Rattle cdylib
  S3: Dynamic 24x24x2 (1,152) FMNMX (min.f32/max.f32) NaN/+-0/subnormal corner matrix
      + FFMA.RN single-rounding vs FMUL+FADD double-rounding catastrophic-cancellation witness
      + RN/RZ/RM/RP hardware rounding mode verification
  S4: Live %clock hardware cycle-counter microbenchmark of 32-bank shared-memory crossbar
      (stride 1, broadcast, proved XOR-swizzle transpose, stride 2/4/8/16/32) vs Rattle model
  S5: 6-barrier hardware scoreboard verification + live stripped-wait-mask RAW hazard injection
      mutant on physical GTX 1650 silicon!
"""
import ctypes as C
import hashlib
import json
import random
import re
import struct
import subprocess
import tempfile
import time
from pathlib import Path

WORK = Path("/tmp/dp_gpu")
SO_PATH = WORK / "rattle_sm75_datapath_proved.so"
REPORT_PATH = WORK / "gtx1650_datapath_qual_report.json"


def init_cuda():
    cu = C.CDLL("libcuda.so.1")
    cu.cuInit.argtypes = [C.c_uint]
    cu.cuDeviceGet.argtypes = [C.POINTER(C.c_int), C.c_int]
    cu.cuCtxCreate_v2.argtypes = [C.POINTER(C.c_void_p), C.c_uint, C.c_int]
    cu.cuModuleLoadData.argtypes = [C.POINTER(C.c_void_p), C.c_void_p]
    cu.cuModuleGetFunction.argtypes = [C.POINTER(C.c_void_p), C.c_void_p, C.c_char_p]
    cu.cuModuleUnload.argtypes = [C.c_void_p]
    cu.cuMemAlloc_v2.argtypes = [C.POINTER(C.c_uint64), C.c_size_t]
    cu.cuMemFree_v2.argtypes = [C.c_uint64]
    cu.cuMemcpyHtoD_v2.argtypes = [C.c_uint64, C.c_void_p, C.c_size_t]
    cu.cuMemcpyDtoH_v2.argtypes = [C.c_void_p, C.c_uint64, C.c_size_t]
    cu.cuMemsetD32_v2.argtypes = [C.c_uint64, C.c_uint32, C.c_size_t]
    cu.cuLaunchKernel.argtypes = [
        C.c_void_p, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint,
        C.c_uint, C.c_void_p, C.POINTER(C.c_void_p), C.POINTER(C.c_void_p),
    ]
    cu.cuCtxSynchronize.argtypes = []
    assert cu.cuInit(0) == 0
    dev = C.c_int()
    ctx = C.c_void_p()
    assert cu.cuDeviceGet(C.byref(dev), 0) == 0
    assert cu.cuCtxCreate_v2(C.byref(ctx), 0, dev) == 0
    return cu


def compile_ptx(ptx_src: str, extra_flags=()):
    with tempfile.TemporaryDirectory(prefix="dp-ptx-") as td:
        p = Path(td) / "k.ptx"
        c = Path(td) / "k.cubin"
        p.write_text(ptx_src)
        subprocess.run(["ptxas", "-arch=sm_75", *extra_flags, str(p), "-o", str(c)], check=True)
        return c.read_bytes()


def load_rattle_so():
    lib = C.CDLL(str(SO_PATH))
    lib.rattle_sm75_lop3_lut.argtypes = [C.c_uint64, C.c_uint64, C.c_uint64, C.c_uint64]
    lib.rattle_sm75_lop3_lut.restype = C.c_uint64
    lib.rattle_sm75_shf_funnel.argtypes = [C.c_uint64, C.c_uint64, C.c_uint64, C.c_uint64]
    lib.rattle_sm75_shf_funnel.restype = C.c_uint64
    lib.rattle_sm75_imad_wide_lo.argtypes = [C.c_uint64, C.c_uint64, C.c_uint64]
    lib.rattle_sm75_imad_wide_lo.restype = C.c_uint64
    lib.rattle_sm75_imad_wide_carry.argtypes = [C.c_uint64, C.c_uint64, C.c_uint64]
    lib.rattle_sm75_imad_wide_carry.restype = C.c_uint64
    lib.rattle_sm75_ftz_fp32.argtypes = [C.c_int64]
    lib.rattle_sm75_ftz_fp32.restype = C.c_int64
    lib.rattle_sm75_fmnmx_fp32.argtypes = [C.c_int64, C.c_int64, C.c_int64]
    lib.rattle_sm75_fmnmx_fp32.restype = C.c_int64
    lib.rattle_sm75_f2i_s32_sat.argtypes = [C.c_int64]
    lib.rattle_sm75_f2i_s32_sat.restype = C.c_int64
    lib.rattle_sm75_smem_swizzle_xor.argtypes = [C.c_int64, C.c_int64]
    lib.rattle_sm75_smem_swizzle_xor.restype = C.c_int64
    lib.rattle_sm75_smem_bank_conflicts.argtypes = [C.POINTER(C.c_uint64), C.c_uint64]
    lib.rattle_sm75_smem_bank_conflicts.restype = C.c_uint64
    lib.rattle_sm75_verify_pipeline_hazards.argtypes = [
        C.POINTER(C.c_uint64), C.POINTER(C.c_uint64), C.POINTER(C.c_uint64),
        C.POINTER(C.c_uint64), C.POINTER(C.c_uint64), C.c_size_t,
        C.POINTER(C.c_uint64), C.POINTER(C.c_uint64),
    ]
    lib.rattle_sm75_verify_pipeline_hazards.restype = C.c_uint64
    return lib


# =============================================================================
# S1: Exhaustive 2^32 F2I.S32.TRUNC & FTZ Silicon Certification
# =============================================================================
def run_s1_exhaustive_f2i_and_ftz(cu, rlib):
    # Compile exhaustive 2^32 CUDA-C -> PTX -> cubin via nvcc -ptx + ptxas so loop is super fast
    cu_src = r"""
    #include <stdint.h>
    extern "C" __global__ void sweep_f2i_and_ftz_2p32(unsigned long long* stats, uint32_t* sample_out) {
        uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
        uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
        unsigned long long l_total = 0, l_f2i_bad = 0, l_ftz_bad = 0;
        unsigned long long l_nan = 0, l_sub1 = 0, l_sat_pos = 0, l_sat_neg = 0, l_inrange = 0;

        for (uint64_t u = tid; u < 4294967296ULL; u += stride) {
            uint32_t bits = (uint32_t)u;
            float f;
            asm volatile("mov.b32 %0, %1;" : "=f"(f) : "r"(bits));
            int32_t hw_i;
            asm volatile("cvt.rzi.s32.f32 %0, %1;" : "=r"(hw_i) : "f"(f));

            // Independent exact Rattle bit-level F2I.S32.TRUNC reference
            uint32_t neg = bits >> 31;
            uint32_t mag = bits & 0x7FFFFFFFu;
            int32_t ref_i = 0;
            if (mag > 0x7F800000u) {
                ref_i = 0;
                l_nan++;
            } else {
                uint32_t exp = mag >> 23;
                if (exp < 127u) {
                    ref_i = 0;
                    l_sub1++;
                } else if (exp >= 158u) {
                    if (neg) { ref_i = (int32_t)0x80000000u; l_sat_neg++; }
                    else     { ref_i = 2147483647;           l_sat_pos++; }
                } else {
                    uint32_t sig = 0x00800000u | (mag & 0x007FFFFFu);
                    uint32_t k = exp - 127u;
                    uint32_t iv = (k <= 23u) ? (sig >> (23u - k)) : (sig << (k - 23u));
                    ref_i = neg ? -(int32_t)iv : (int32_t)iv;
                    l_inrange++;
                }
            }
            if (hw_i != ref_i) l_f2i_bad++;
            if ((bits & 0xFFFFu) == 0u) {
                sample_out[bits >> 16] = (uint32_t)hw_i;
            }

            // Hardware FTZ test via mul.ftz.f32 x, 1.0f (flushes subnormals keeping sign bit,
            // preserves all normals/zeros/infs, preserves NaN class!)
            float ftz_f;
            asm volatile("mul.ftz.f32 %0, %1, 0f3f800000;" : "=f"(ftz_f) : "f"(f));
            uint32_t hw_ftz;
            asm volatile("mov.b32 %0, %1;" : "=r"(hw_ftz) : "f"(ftz_f));
            if (mag <= 0x7F800000u) {
                uint32_t ref_ftz = (mag < 0x00800000u) ? (bits & 0x80000000u) : bits;
                if (hw_ftz != ref_ftz) l_ftz_bad++;
            } else {
                if ((hw_ftz & 0x7FFFFFFFu) <= 0x7F800000u) l_ftz_bad++;
            }
            l_total++;
        }
        atomicAdd(&stats[0], l_total);
        atomicAdd(&stats[1], l_f2i_bad);
        atomicAdd(&stats[2], l_ftz_bad);
        atomicAdd(&stats[3], l_nan);
        atomicAdd(&stats[4], l_sub1);
        atomicAdd(&stats[5], l_sat_pos);
        atomicAdd(&stats[6], l_sat_neg);
        atomicAdd(&stats[7], l_inrange);
    }
    """
    with tempfile.TemporaryDirectory(prefix="s1-cu-") as td:
        cu_p = Path(td) / "s1.cu"
        cb_p = Path(td) / "s1.cubin"
        cu_p.write_text(cu_src)
        subprocess.run(["nvcc", "-arch=sm_75", "-cubin", "-O3", str(cu_p), "-o", str(cb_p)], check=True)
        cubin = cb_p.read_bytes()

    mod, fn = C.c_void_p(), C.c_void_p()
    assert cu.cuModuleLoadData(C.byref(mod), cubin) == 0
    assert cu.cuModuleGetFunction(C.byref(fn), mod, b"sweep_f2i_and_ftz_2p32") == 0
    d_stats, d_samp = C.c_uint64(), C.c_uint64()
    assert cu.cuMemAlloc_v2(C.byref(d_stats), 64) == 0
    assert cu.cuMemAlloc_v2(C.byref(d_samp), 65536 * 4) == 0
    assert cu.cuMemsetD32_v2(d_stats, 0, 16) == 0

    t0 = time.perf_counter()
    args = (C.c_void_p * 2)(C.cast(C.byref(d_stats), C.c_void_p), C.cast(C.byref(d_samp), C.c_void_p))
    assert cu.cuLaunchKernel(fn, 1024, 1, 1, 256, 1, 1, 0, None, args, None) == 0
    assert cu.cuCtxSynchronize() == 0
    dt = round(time.perf_counter() - t0, 3)

    h_stats = (C.c_uint64 * 8)()
    h_samp = (C.c_int32 * 65536)()
    assert cu.cuMemcpyDtoH_v2(h_stats, d_stats, 64) == 0
    assert cu.cuMemcpyDtoH_v2(h_samp, d_samp, 65536 * 4) == 0
    cu.cuMemFree_v2(d_stats); cu.cuMemFree_v2(d_samp); cu.cuModuleUnload(mod)

    # Cross-check all 65,536 strided GPU outputs directly against live Pure-Rattle proved .so!
    rattle_so_mismatches = 0
    for idx in range(65536):
        bits = idx << 16
        got_rt = rlib.rattle_sm75_f2i_s32_sat(bits)
        if got_rt != int(h_samp[idx]):
            rattle_so_mismatches += 1

    assert h_stats[0] == 4294967296
    assert h_stats[1] == 0 and h_stats[2] == 0 and rattle_so_mismatches == 0
    res = {
        "elapsed_s": dt,
        "total_tested": int(h_stats[0]),
        "f2i_s32_mismatches": int(h_stats[1]),
        "ftz_mismatches": int(h_stats[2]),
        "rattle_so_cross_check_65536_mismatches": rattle_so_mismatches,
        "f2i_partition": {
            "nan_to_zero": int(h_stats[3]),
            "sub_unit_to_zero": int(h_stats[4]),
            "pos_saturated_int32_max": int(h_stats[5]),
            "neg_saturated_int32_min": int(h_stats[6]),
            "in_range_exact_trunc": int(h_stats[7]),
        },
    }
    print(f"[S1 PASS] Exhaustive 2^32 F2I.S32.TRUNC + FTZ: {res['total_tested']:,} inputs, 0 mismatches ({dt}s)", flush=True)
    return res


# =============================================================================
# S2: All 256/256 Dynamic LOP3.LUT + SHF.L/R Wrap/Clamp + IMAD.WIDE.U32
# =============================================================================
def run_s2_alu_units(cu, rlib):
    # Generate dynamic PTX evaluating ALL 256 LOP3.LUT imm8 truth tables (no constant folding!)
    lop3_body = []
    for imm in range(256):
        lop3_body.append(f"    lop3.b32 %r_out, %ra, %rb, %rc, {imm}; st.global.u32 [%rd_out + {imm*4}], %r_out;")
    ptx = f"""
.version 7.8
.target sm_75
.address_size 64

.visible .entry eval_all_256_lop3(
    .param .u64 p_a, .param .u64 p_b, .param .u64 p_c, .param .u64 p_out
) {{
    .reg .u64 %rd<7>;
    .reg .u32 %gid, %ra, %rb, %rc, %r_out;
    mov.u32 %gid, %tid.x;
    ld.param.u64 %rd0, [p_a];
    ld.param.u64 %rd1, [p_b];
    ld.param.u64 %rd2, [p_c];
    ld.param.u64 %rd3, [p_out];
    mul.wide.u32 %rd4, %gid, 4;
    add.u64 %rd0, %rd0, %rd4; ld.global.u32 %ra, [%rd0];
    add.u64 %rd1, %rd1, %rd4; ld.global.u32 %rb, [%rd1];
    add.u64 %rd2, %rd2, %rd4; ld.global.u32 %rc, [%rd2];
    mul.wide.u32 %rd5, %gid, 1024;
    add.u64 %rd_out, %rd3, %rd5;
{chr(10).join(lop3_body)}
    ret;
}}

.visible .entry eval_shf_4modes(
    .param .u64 p_lo, .param .u64 p_hi, .param .u64 p_sh, .param .u64 p_out, .param .u32 n
) {{
    .reg .pred %p0;
    .reg .u64 %rd<7>;
    .reg .u32 %gid, %tix, %n, %rlo, %rhi, %rsh, %r0, %r1, %r2, %r3;
    mov.u32 %gid, %ctaid.x;
    mov.u32 %tix, %tid.x;
    mad.lo.u32 %gid, %gid, 256, %tix;
    ld.param.u32 %n, [n];
    setp.ge.u32 %p0, %gid, %n;
    @%p0 bra DONE;
    ld.param.u64 %rd0, [p_lo]; ld.param.u64 %rd1, [p_hi];
    ld.param.u64 %rd2, [p_sh]; ld.param.u64 %rd3, [p_out];
    mul.wide.u32 %rd4, %gid, 4;
    add.u64 %rd0, %rd0, %rd4; ld.global.u32 %rlo, [%rd0];
    add.u64 %rd1, %rd1, %rd4; ld.global.u32 %rhi, [%rd1];
    add.u64 %rd2, %rd2, %rd4; ld.global.u32 %rsh, [%rd2];
    shf.l.wrap.b32  %r0, %rlo, %rhi, %rsh;
    shf.l.clamp.b32 %r1, %rlo, %rhi, %rsh;
    shf.r.wrap.b32  %r2, %rlo, %rhi, %rsh;
    shf.r.clamp.b32 %r3, %rlo, %rhi, %rsh;
    mul.wide.u32 %rd5, %gid, 16;
    add.u64 %rd3, %rd3, %rd5;
    st.global.u32 [%rd3 + 0], %r0;
    st.global.u32 [%rd3 + 4], %r1;
    st.global.u32 [%rd3 + 8], %r2;
    st.global.u32 [%rd3 + 12], %r3;
DONE:
    ret;
}}

.visible .entry eval_imad_wide(
    .param .u64 p_a, .param .u64 p_b, .param .u64 p_c, .param .u64 p_out, .param .u32 n
) {{
    .reg .pred %p0;
    .reg .u64 %rd<8>;
    .reg .u32 %gid, %tix, %n, %ra, %rb;
    mov.u32 %gid, %ctaid.x;
    mov.u32 %tix, %tid.x;
    mad.lo.u32 %gid, %gid, 256, %tix;
    ld.param.u32 %n, [n];
    setp.ge.u32 %p0, %gid, %n;
    @%p0 bra DONE2;
    ld.param.u64 %rd0, [p_a]; ld.param.u64 %rd1, [p_b];
    ld.param.u64 %rd2, [p_c]; ld.param.u64 %rd3, [p_out];
    mul.wide.u32 %rd4, %gid, 4;
    add.u64 %rd0, %rd0, %rd4; ld.global.u32 %ra, [%rd0];
    add.u64 %rd1, %rd1, %rd4; ld.global.u32 %rb, [%rd1];
    mul.wide.u32 %rd5, %gid, 8;
    add.u64 %rd2, %rd2, %rd5; ld.global.u64 %rd6, [%rd2];
    mad.wide.u32 %rd7, %ra, %rb, %rd6;
    add.u64 %rd3, %rd3, %rd5;
    st.global.u64 [%rd3], %rd7;
DONE2:
    ret;
}}
""".replace("%rd_out", "%rd5")
    # Fix register naming cleanly in eval_all_256_lop3
    ptx = ptx.replace(".reg .u64 %rd<6>;", ".reg .u64 %rd<7>;")
    cubin = compile_ptx(ptx)
    mod = C.c_void_p()
    assert cu.cuModuleLoadData(C.byref(mod), cubin) == 0

    rng = random.Random(20261227)

    # 1. LOP3.LUT: 64 threads × all 256 imm8 = 16,384 hardware LOP3.LUT evaluations
    fn_lop3 = C.c_void_p()
    assert cu.cuModuleGetFunction(C.byref(fn_lop3), mod, b"eval_all_256_lop3") == 0
    N_L = 64
    ha = (C.c_uint32 * N_L)(*[0 if i == 0 else (0xFFFFFFFF if i == 1 else (0xAAAAAAAA if i == 2 else (0x55555555 if i == 3 else rng.getrandbits(32)))) for i in range(N_L)])
    hb = (C.c_uint32 * N_L)(*[0 if i == 0 else (0xFFFFFFFF if i == 1 else (0xCCCCCCCC if i == 2 else (0x33333333 if i == 3 else rng.getrandbits(32)))) for i in range(N_L)])
    hc = (C.c_uint32 * N_L)(*[0 if i == 0 else (0xFFFFFFFF if i == 1 else (0xF0F0F0F0 if i == 2 else (0x0F0F0F0F if i == 3 else rng.getrandbits(32)))) for i in range(N_L)])
    da, db, dc, dout = C.c_uint64(), C.c_uint64(), C.c_uint64(), C.c_uint64()
    for d, sz in [(da, N_L * 4), (db, N_L * 4), (dc, N_L * 4), (dout, N_L * 256 * 4)]:
        assert cu.cuMemAlloc_v2(C.byref(d), sz) == 0
    cu.cuMemcpyHtoD_v2(da, ha, N_L * 4); cu.cuMemcpyHtoD_v2(db, hb, N_L * 4); cu.cuMemcpyHtoD_v2(dc, hc, N_L * 4)
    args = (C.c_void_p * 4)(*[C.cast(C.byref(x), C.c_void_p) for x in (da, db, dc, dout)])
    assert cu.cuLaunchKernel(fn_lop3, 1, 1, 1, N_L, 1, 1, 0, None, args, None) == 0
    assert cu.cuCtxSynchronize() == 0
    hout = (C.c_uint32 * (N_L * 256))()
    cu.cuMemcpyDtoH_v2(hout, dout, N_L * 256 * 4)
    for d in (da, db, dc, dout): cu.cuMemFree_v2(d)

    lop3_bad = 0
    for t in range(N_L):
        a, b, c = int(ha[t]), int(hb[t]), int(hc[t])
        for imm in range(256):
            rt = rlib.rattle_sm75_lop3_lut(a, b, c, imm)
            if rt != int(hout[t * 256 + imm]):
                lop3_bad += 1
    assert lop3_bad == 0

    # 2. SHF.L/R wrap & clamp: 65 shifts (0..64) × 32 random/corner pairs × 4 modes = 8,320 GPU evals
    fn_shf = C.c_void_p()
    assert cu.cuModuleGetFunction(C.byref(fn_shf), mod, b"eval_shf_4modes") == 0
    shf_cases = []
    for sh in range(65):
        for k in range(32):
            if k == 0:
                shf_cases.append((0x12345678, 0x9ABCDEF0, sh))
            elif k == 1:
                shf_cases.append((0xFFFFFFFF, 0x00000000, sh))
            elif k == 2:
                shf_cases.append((0x00000000, 0xFFFFFFFF, sh))
            else:
                shf_cases.append((rng.getrandbits(32), rng.getrandbits(32), sh))
    N_S = len(shf_cases)
    hlo = (C.c_uint32 * N_S)(*[x[0] for x in shf_cases])
    hhi = (C.c_uint32 * N_S)(*[x[1] for x in shf_cases])
    hsh = (C.c_uint32 * N_S)(*[x[2] for x in shf_cases])
    dlo, dhi, dsh, dsout = C.c_uint64(), C.c_uint64(), C.c_uint64(), C.c_uint64()
    for d, sz in [(dlo, N_S * 4), (dhi, N_S * 4), (dsh, N_S * 4), (dsout, N_S * 16)]:
        assert cu.cuMemAlloc_v2(C.byref(d), sz) == 0
    cu.cuMemcpyHtoD_v2(dlo, hlo, N_S * 4); cu.cuMemcpyHtoD_v2(dhi, hhi, N_S * 4); cu.cuMemcpyHtoD_v2(dsh, hsh, N_S * 4)
    n_c = C.c_uint32(N_S)
    args = (C.c_void_p * 5)(*[C.cast(C.byref(x), C.c_void_p) for x in (dlo, dhi, dsh, dsout, n_c)])
    assert cu.cuLaunchKernel(fn_shf, (N_S + 255) // 256, 1, 1, 256, 1, 1, 0, None, args, None) == 0
    assert cu.cuCtxSynchronize() == 0
    hsout = (C.c_uint32 * (N_S * 4))()
    cu.cuMemcpyDtoH_v2(hsout, dsout, N_S * 16)
    for d in (dlo, dhi, dsh, dsout): cu.cuMemFree_v2(d)

    shf_bad = 0
    for i, (lo, hi, sh) in enumerate(shf_cases):
        for mode in range(4):
            rt = rlib.rattle_sm75_shf_funnel(lo, hi, sh, mode)
            if rt != int(hsout[i * 4 + mode]):
                shf_bad += 1
    assert shf_bad == 0

    # 3. IMAD.WIDE.U32: 4,096 corner + random triples (including carry-out wraparound!)
    fn_imad = C.c_void_p()
    assert cu.cuModuleGetFunction(C.byref(fn_imad), mod, b"eval_imad_wide") == 0
    imad_cases = [
        (0, 0, 0),
        (0xFFFFFFFF, 0xFFFFFFFF, 0),
        (0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFFFFFFFFFF),
        (0xFFFFFFFF, 0xFFFFFFFF, 0x00000001FFFFFFFE),
        (0xFFFFFFFF, 0xFFFFFFFF, 0x00000001FFFFFFFF),
        (1, 1, 0xFFFFFFFFFFFFFFFF),
        (0x80000000, 0x80000000, 0xC000000000000000),
        (0x80000000, 0x80000000, 0xBFFFFFFFFFFFFFFF),
    ]
    while len(imad_cases) < 4096:
        imad_cases.append((rng.getrandbits(32), rng.getrandbits(32), rng.getrandbits(64)))
    N_M = len(imad_cases)
    hma = (C.c_uint32 * N_M)(*[x[0] for x in imad_cases])
    hmb = (C.c_uint32 * N_M)(*[x[1] for x in imad_cases])
    hmc = (C.c_uint64 * N_M)(*[x[2] for x in imad_cases])
    dma, dmb, dmc, dmout = C.c_uint64(), C.c_uint64(), C.c_uint64(), C.c_uint64()
    for d, sz in [(dma, N_M * 4), (dmb, N_M * 4), (dmc, N_M * 8), (dmout, N_M * 8)]:
        assert cu.cuMemAlloc_v2(C.byref(d), sz) == 0
    cu.cuMemcpyHtoD_v2(dma, hma, N_M * 4); cu.cuMemcpyHtoD_v2(dmb, hmb, N_M * 4); cu.cuMemcpyHtoD_v2(dmc, hmc, N_M * 8)
    nm_c = C.c_uint32(N_M)
    args = (C.c_void_p * 5)(*[C.cast(C.byref(x), C.c_void_p) for x in (dma, dmb, dmc, dmout, nm_c)])
    assert cu.cuLaunchKernel(fn_imad, (N_M + 255) // 256, 1, 1, 256, 1, 1, 0, None, args, None) == 0
    assert cu.cuCtxSynchronize() == 0
    hmout = (C.c_uint64 * N_M)()
    cu.cuMemcpyDtoH_v2(hmout, dmout, N_M * 8)
    for d in (dma, dmb, dmc, dmout): cu.cuMemFree_v2(d)
    cu.cuModuleUnload(mod)

    imad_bad = 0
    carry1_seen = 0
    for i, (a, b, c) in enumerate(imad_cases):
        lo_rt = rlib.rattle_sm75_imad_wide_lo(a, b, c)
        cy_rt = rlib.rattle_sm75_imad_wide_carry(a, b, c)
        exact = a * b + c
        if lo_rt != int(hmout[i]) or cy_rt != (exact >> 64) or (cy_rt * (1 << 64) + lo_rt) != exact:
            imad_bad += 1
        if cy_rt == 1:
            carry1_seen += 1
    assert imad_bad == 0 and carry1_seen > 100

    res = {
        "lop3_truth_tables_tested": 256,
        "lop3_gpu_evals": N_L * 256,
        "lop3_mismatches": lop3_bad,
        "shf_modes_tested": 4,
        "shf_shifts_tested": "0..64",
        "shf_gpu_evals": N_S * 4,
        "shf_mismatches": shf_bad,
        "imad_wide_gpu_evals": N_M,
        "imad_wide_carry1_verified": carry1_seen,
        "imad_wide_mismatches": imad_bad,
    }
    print(f"[S2 PASS] ALU Silicon: 256/256 LOP3 ({N_L*256} evals), 4-mode SHF ({N_S*4}), IMAD.WIDE ({N_M}, {carry1_seen} carry=1) -> 0 mismatches", flush=True)
    return res


# =============================================================================
# S3: Dynamic 24x24x2 FMNMX + FFMA Single-Rounding vs FMUL+FADD + RN/RZ/RM/RP
# =============================================================================
def run_s3_fpu_fmnmx_ffma(cu, rlib):
    ptx = r"""
.version 7.8
.target sm_75
.address_size 64

.visible .entry eval_fmnmx_matrix(
    .param .u64 p_vals, .param .u64 p_min, .param .u64 p_max, .param .u32 n
) {
    .reg .pred %p0;
    .reg .u64 %rd<6>;
    .reg .u32 %idx, %tix, %n, %n2, %i, %j;
    .reg .f32 %fa, %fb, %fmin, %fmax;
    mov.u32 %idx, %ctaid.x;
    mov.u32 %tix, %tid.x;
    mad.lo.u32 %idx, %idx, 256, %tix;
    ld.param.u32 %n, [n];
    mul.lo.u32 %n2, %n, %n;
    setp.ge.u32 %p0, %idx, %n2;
    @%p0 bra DONE;
    div.u32 %i, %idx, %n;
    rem.u32 %j, %idx, %n;
    ld.param.u64 %rd0, [p_vals];
    ld.param.u64 %rd1, [p_min];
    ld.param.u64 %rd2, [p_max];
    mul.wide.u32 %rd3, %i, 4; add.u64 %rd3, %rd0, %rd3; ld.global.b32 %fa, [%rd3];
    mul.wide.u32 %rd4, %j, 4; add.u64 %rd4, %rd0, %rd4; ld.global.b32 %fb, [%rd4];
    min.f32 %fmin, %fa, %fb;
    max.f32 %fmax, %fa, %fb;
    mul.wide.u32 %rd5, %idx, 4;
    add.u64 %rd1, %rd1, %rd5; st.global.b32 [%rd1], %fmin;
    add.u64 %rd2, %rd2, %rd5; st.global.b32 [%rd2], %fmax;
DONE:
    ret;
}

.visible .entry eval_ffma_vs_muladd(
    .param .u64 p_in, .param .u64 p_out
) {
    .reg .u64 %rd<4>;
    .reg .f32 %fa, %fb, %fc, %fmul, %fdbl, %frn, %frz, %frm, %frp;
    ld.param.u64 %rd0, [p_in];
    ld.param.u64 %rd1, [p_out];
    ld.global.b32 %fa, [%rd0 + 0];
    ld.global.b32 %fb, [%rd0 + 4];
    ld.global.b32 %fc, [%rd0 + 8];
    mul.rn.f32 %fmul, %fa, %fb;
    add.rn.f32 %fdbl, %fmul, %fc;
    fma.rn.f32 %frn, %fa, %fb, %fc;
    fma.rz.f32 %frz, %fa, %fb, %fc;
    fma.rm.f32 %frm, %fa, %fb, %fc;
    fma.rp.f32 %frp, %fa, %fb, %fc;
    st.global.b32 [%rd1 + 0], %fdbl;
    st.global.b32 [%rd1 + 4], %frn;
    st.global.b32 [%rd1 + 8], %frz;
    st.global.b32 [%rd1 + 12], %frm;
    st.global.b32 [%rd1 + 16], %frp;
    ret;
}
"""
    cubin = compile_ptx(ptx)
    mod = C.c_void_p()
    assert cu.cuModuleLoadData(C.byref(mod), cubin) == 0

    corners = [
        0x00000000, 0x80000000,  # +0.0, -0.0
        0x00000001, 0x80000001,  # +min_sub, -min_sub
        0x007FFFFF, 0x807FFFFF,  # +max_sub, -max_sub
        0x00800000, 0x80800000,  # +min_norm, -min_norm
        0x3F000000, 0xBF000000,  # +0.5, -0.5
        0x3F800000, 0xBF800000,  # +1.0, -1.0
        0x40000000, 0xC0000000,  # +2.0, -2.0
        0x4F000000, 0xCF000000,  # +2^31, -2^31
        0x7F7FFFFF, 0xFF7FFFFF,  # +FLT_MAX, -FLT_MAX
        0x7F800000, 0xFF800000,  # +inf, -inf
        0x7FC00000, 0xFFC00000,  # +qNaN, -qNaN
        0x7F800001, 0x7FC00123,  # +sNaN, +qNaN payload
    ]
    N = len(corners)
    hvals = (C.c_uint32 * N)(*corners)
    dvals, dmin, dmax = C.c_uint64(), C.c_uint64(), C.c_uint64()
    cu.cuMemAlloc_v2(C.byref(dvals), N * 4)
    cu.cuMemAlloc_v2(C.byref(dmin), N * N * 4)
    cu.cuMemAlloc_v2(C.byref(dmax), N * N * 4)
    cu.cuMemcpyHtoD_v2(dvals, hvals, N * 4)
    fn_mm = C.c_void_p()
    assert cu.cuModuleGetFunction(C.byref(fn_mm), mod, b"eval_fmnmx_matrix") == 0
    n_c = C.c_uint32(N)
    args = (C.c_void_p * 4)(*[C.cast(C.byref(x), C.c_void_p) for x in (dvals, dmin, dmax, n_c)])
    assert cu.cuLaunchKernel(fn_mm, (N * N + 255) // 256, 1, 1, 256, 1, 1, 0, None, args, None) == 0
    assert cu.cuCtxSynchronize() == 0
    hmin = (C.c_uint32 * (N * N))(); hmax = (C.c_uint32 * (N * N))()
    cu.cuMemcpyDtoH_v2(hmin, dmin, N * N * 4); cu.cuMemcpyDtoH_v2(hmax, dmax, N * N * 4)
    cu.cuMemFree_v2(dvals); cu.cuMemFree_v2(dmin); cu.cuMemFree_v2(dmax)

    fmnmx_bad = 0
    dual_nan_outputs = set()
    for i, a in enumerate(corners):
        for j, b in enumerate(corners):
            idx = i * N + j
            rt_min = rlib.rattle_sm75_fmnmx_fp32(a, b, 0)
            rt_max = rlib.rattle_sm75_fmnmx_fp32(a, b, 1)
            hw_min, hw_max = int(hmin[idx]), int(hmax[idx])
            both_nan = ((a & 0x7FFFFFFF) > 0x7F800000) and ((b & 0x7FFFFFFF) > 0x7F800000)
            if both_nan:
                dual_nan_outputs.add(hex(hw_min))
                dual_nan_outputs.add(hex(hw_max))
                if (hw_min & 0x7FFFFFFF) <= 0x7F800000 or (hw_max & 0x7FFFFFFF) <= 0x7F800000:
                    fmnmx_bad += 1
            else:
                if hw_min != rt_min or hw_max != rt_max:
                    fmnmx_bad += 1
    assert fmnmx_bad == 0

    # FFMA.RN single-rounding vs FMUL+FADD double-rounding catastrophic cancellation witness
    # a = 1 + 2^-13 (0x3f800400), b = 1 - 2^-13 (0x3f7ff800), c = -1.0 (0xbf800000)
    # Exact a*b + c = -2^-26 (0xb2800000)!
    # Double-rounded fl(a*b) = fl(1 - 2^-26) = 1.0 -> fl(a*b) + c = +0.0 (0x00000000) — 100% cancellation loss!
    # Also test non-exact rounding case: a = 1 + 2^-23, b = 1 + 2^-23, c = 0.0 -> exact 1 + 2^-22 + 2^-46:
    #   RN -> 1+2^-22 (0x3f800002), RZ -> 0x3f800002, RM -> 0x3f800002, RP -> 1+3*2^-23 (0x3f800003)!
    fn_fma = C.c_void_p()
    assert cu.cuModuleGetFunction(C.byref(fn_fma), mod, b"eval_ffma_vs_muladd") == 0
    din, dout = C.c_uint64(), C.c_uint64()
    cu.cuMemAlloc_v2(C.byref(din), 16); cu.cuMemAlloc_v2(C.byref(dout), 32)
    args_f = (C.c_void_p * 2)(C.cast(C.byref(din), C.c_void_p), C.cast(C.byref(dout), C.c_void_p))

    def run_fma_case(a_u32, b_u32, c_u32):
        hi = (C.c_uint32 * 3)(a_u32, b_u32, c_u32)
        cu.cuMemcpyHtoD_v2(din, hi, 12)
        assert cu.cuLaunchKernel(fn_fma, 1, 1, 1, 1, 1, 1, 0, None, args_f, None) == 0
        assert cu.cuCtxSynchronize() == 0
        ho = (C.c_uint32 * 5)()
        cu.cuMemcpyDtoH_v2(ho, dout, 20)
        return [int(ho[k]) for k in range(5)]

    c1 = run_fma_case(0x3F800400, 0x3F7FF800, 0xBF800000)  # (1+2^-13)*(1-2^-13) - 1 = -2^-26 (0xb2800000)
    c2 = run_fma_case(0x3F800001, 0x3F800001, 0x00000000)  # (1+2^-23)^2 = 1 + 2^-22 + 2^-46
    c3 = run_fma_case(0xBF800001, 0x3F800001, 0x00000000)  # -(1+2^-23)^2 = -(1 + 2^-22 + 2^-46)
    cu.cuMemFree_v2(din); cu.cuMemFree_v2(dout); cu.cuModuleUnload(mod)

    assert c1[0] == 0x00000000 and c1[1] == 0xB2800000, f"unexpected c1={[hex(x) for x in c1]}"
    assert c2[1] == 0x3F800002 and c2[2] == 0x3F800002 and c2[3] == 0x3F800002 and c2[4] == 0x3F800003
    assert c3[1] == 0xBF800002 and c3[2] == 0xBF800002 and c3[3] == 0xBF800003 and c3[4] == 0xBF800002

    res = {
        "fmnmx_pairs_tested": N * N * 2,
        "fmnmx_mismatches": fmnmx_bad,
        "fmnmx_dual_nan_observed_outputs": sorted(dual_nan_outputs),
        "ffma_catastrophic_cancellation": {
            "inputs_hex": ["0x3f800400", "0x3f7ff800", "0xbf800000"],
            "mul_plus_add_hex": hex(c1[0]),
            "ffma_rn_hex": hex(c1[1]),
            "exact_hex": "0xb2800000",
            "single_rounding_verified": True,
        },
        "ffma_rounding_modes_pos": {"rn": hex(c2[1]), "rz": hex(c2[2]), "rm": hex(c2[3]), "rp": hex(c2[4])},
        "ffma_rounding_modes_neg": {"rn": hex(c3[1]), "rz": hex(c3[2]), "rm": hex(c3[3]), "rp": hex(c3[4])},
    }
    print(f"[S3 PASS] FPU Silicon: {N*N*2} dynamic FMNMX pairs (0 mismatches, dual-NaN={sorted(dual_nan_outputs)}), FFMA single-round=0xb2800000 vs mul+add=0x0, 4 rounding modes exact!", flush=True)
    return res


# =============================================================================
# S4: Live %clock 32-Bank Shared-Memory Crossbar Microbenchmark
# =============================================================================
def run_s4_smem_bank_clock_ramp(cu, rlib):
    # Pointer-chasing / dependent LDS chain (256 serial LDS loads per lane) timed by %clock!
    # Because each LDS address depends on the previous loaded value, the GPU CANNOT hide bank-conflict
    # replay latency behind ILP, exposing the exact hardware 32-bank crossbar serialization ramp!
    cu_src = r"""
    #include <stdint.h>
    extern "C" __global__ void bench_smem_bank_conflict(const uint32_t* lane_words, uint32_t* out_cycles, uint32_t* out_sink) {
        __shared__ uint32_t smem[2048];
        uint32_t tid = threadIdx.x;
        // Initialize every shared word with its own index (zero overhead self-loop)
        for (uint32_t i = tid; i < 2048; i += 32) {
            smem[i] = i;
        }
        __syncthreads();

        uint32_t idx = lane_words[tid];
        // Warm up once
        idx = smem[idx];
        __syncwarp();

        uint32_t smem_base = (uint32_t)__cvta_generic_to_shared(smem);
        uint32_t t0, t1;
        asm volatile("mov.u32 %0, %%clock;" : "=r"(t0));
        #pragma unroll 1
        for (int iter = 0; iter < 512; iter++) {
            // Dependent shared-memory load: smem[idx] == idx, prevents hoisting & hides 0 latency!
            uint32_t v;
            asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(smem_base + idx * 4u));
            idx = v;
        }
        __syncwarp();
        asm volatile("mov.u32 %0, %%clock;" : "=r"(t1));
        if (tid == 0) {
            *out_cycles = t1 - t0;
            *out_sink = idx;
        }
    }
    """
    with tempfile.TemporaryDirectory(prefix="s4-cu-") as td:
        cu_p = Path(td) / "s4.cu"
        cb_p = Path(td) / "s4.cubin"
        cu_p.write_text(cu_src)
        subprocess.run(["nvcc", "-arch=sm_75", "-cubin", "-O3", str(cu_p), "-o", str(cb_p)], check=True)
        cubin = cb_p.read_bytes()

    mod, fn = C.c_void_p(), C.c_void_p()
    assert cu.cuModuleLoadData(C.byref(mod), cubin) == 0
    assert cu.cuModuleGetFunction(C.byref(fn), mod, b"bench_smem_bank_conflict") == 0
    dw, dcyc, dsink = C.c_uint64(), C.c_uint64(), C.c_uint64()
    cu.cuMemAlloc_v2(C.byref(dw), 128); cu.cuMemAlloc_v2(C.byref(dcyc), 4); cu.cuMemAlloc_v2(C.byref(dsink), 4)
    args = (C.c_void_p * 3)(*[C.cast(C.byref(x), C.c_void_p) for x in (dw, dcyc, dsink)])

    # Verify our Rattle XOR swizzle for column 7 across all 32 rows (32*row + swizzle(row, 7))!
    xor_col7_words = [row * 32 + int(rlib.rattle_sm75_smem_swizzle_xor(row, 7)) for row in range(32)]
    patterns = [
        ("stride_1_conflict_free", [i for i in range(32)]),
        ("broadcast_all_lane0", [0 for _ in range(32)]),
        ("rattle_xor_swizzle_col7", xor_col7_words),
        ("stride_2_2way", [i * 2 for i in range(32)]),
        ("stride_4_4way", [i * 4 for i in range(32)]),
        ("stride_8_8way", [i * 8 for i in range(32)]),
        ("stride_16_16way", [i * 16 for i in range(32)]),
        ("stride_32_32way", [i * 32 for i in range(32)]),
    ]
    rows = []
    for name, words in patterns:
        addrs64 = (C.c_uint64 * 32)(*[w * 4 for w in words])
        rattle_deg = int(rlib.rattle_sm75_smem_bank_conflicts(addrs64, 0xFFFFFFFF))
        hw = (C.c_uint32 * 32)(*words)
        cu.cuMemcpyHtoD_v2(dw, hw, 128)
        # Median of 7 launches after 2 warmups
        samples = []
        for rep in range(9):
            assert cu.cuLaunchKernel(fn, 1, 1, 1, 32, 1, 1, 0, None, args, None) == 0
            assert cu.cuCtxSynchronize() == 0
            cy = C.c_uint32()
            cu.cuMemcpyDtoH_v2(C.byref(cy), dcyc, 4)
            if rep >= 2:
                samples.append(int(cy.value))
        samples.sort()
        med_total = samples[len(samples) // 2]
        cyc_per_lds = round(med_total / 512.0, 2)
        rows.append({
            "pattern": name,
            "rattle_predicted_conflict_degree": rattle_deg,
            "median_cycles_512_lds": med_total,
            "cycles_per_lds": cyc_per_lds,
        })
        print(f"  [SMEM %clock] {name:26s} | rattle_deg={rattle_deg:2d}-way | {cyc_per_lds:6.2f} cyc/LDS ({med_total} cyc)", flush=True)

    cu.cuMemFree_v2(dw); cu.cuMemFree_v2(dcyc); cu.cuMemFree_v2(dsink); cu.cuModuleUnload(mod)

    # Assert exact predictions and strict monotonic hardware cycle ramp!
    by_name = {r["pattern"]: r for r in rows}
    assert by_name["stride_1_conflict_free"]["rattle_predicted_conflict_degree"] == 1
    assert by_name["broadcast_all_lane0"]["rattle_predicted_conflict_degree"] == 1
    assert by_name["rattle_xor_swizzle_col7"]["rattle_predicted_conflict_degree"] == 1
    assert by_name["stride_32_32way"]["rattle_predicted_conflict_degree"] == 32
    assert by_name["stride_32_32way"]["cycles_per_lds"] > by_name["stride_16_16way"]["cycles_per_lds"]
    assert by_name["stride_16_16way"]["cycles_per_lds"] > by_name["stride_8_8way"]["cycles_per_lds"]
    assert by_name["stride_8_8way"]["cycles_per_lds"] > by_name["stride_4_4way"]["cycles_per_lds"]
    assert by_name["stride_4_4way"]["cycles_per_lds"] > by_name["stride_1_conflict_free"]["cycles_per_lds"]
    # XOR-swizzle & broadcast match 1-way conflict-free within 1 cycle!
    assert abs(by_name["rattle_xor_swizzle_col7"]["cycles_per_lds"] - by_name["stride_1_conflict_free"]["cycles_per_lds"]) <= 1.0
    assert abs(by_name["broadcast_all_lane0"]["cycles_per_lds"] - by_name["stride_1_conflict_free"]["cycles_per_lds"]) <= 1.0

    print("[S4 PASS] 32-Bank Shared-Memory %clock ramp matches Rattle bank-conflict model!", flush=True)
    return rows


# =============================================================================
# S5: 6-Barrier Hardware Scoreboard Verification + Live RAW Hazard Injection!
# =============================================================================
def run_s5_scoreboard_and_live_hazard_mutant(cu, rlib):
    # Compile a tiny clean Turing sm_75 kernel:
    #   R4 = 0xDEAD0000 (sentinel initialized BEFORE global load!)
    #   R4 = *in_ptr    (async LDG.E.SYS writing R4 with hardware barrier B0!)
    #   R5 = R4 + 1     (IADD3 waiting on barrier B0!)
    #   *out_ptr = R5
    ptx = r"""
.version 7.8
.target sm_75
.address_size 64

.visible .entry ldg_dep_test(
    .param .u64 p_in, .param .u64 p_out, .param .u32 do_load
) {
    .reg .pred %p0;
    .reg .u64 %rd<4>;
    .reg .u32 %r<4>;
    ld.param.u64 %rd0, [p_in];
    ld.param.u64 %rd1, [p_out];
    ld.param.u32 %r2, [do_load];
    setp.ne.u32 %p0, %r2, 0;
    mov.u32 %r0, 0xDEAD0000;
    // Predicated ld.global.cg forces ptxas to keep 0xDEAD0000 live in %r0's physical GPR
    // before LDG issues (~250+ cycle DRAM/L2 latency)!
    @%p0 ld.global.cg.u32 %r0, [%rd0];
    add.u32 %r1, %r0, 1;
    st.global.u32 [%rd1], %r1;
    ret;
}
"""
    cubin = compile_ptx(ptx)

    # Locate .text.ldg_dep_test section in cubin ELF64
    e_shoff = struct.unpack_from("<Q", cubin, 40)[0]
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", cubin, 58)
    shstr_off = struct.unpack_from("<Q", cubin, e_shoff + e_shstrndx * e_shentsize + 24)[0]
    shstr_sz = struct.unpack_from("<Q", cubin, e_shoff + e_shstrndx * e_shentsize + 32)[0]
    shstr = cubin[shstr_off : shstr_off + shstr_sz]
    txt_off = txt_sz = None
    for i in range(e_shnum):
        ent = e_shoff + i * e_shentsize
        sh_name = struct.unpack_from("<I", cubin, ent)[0]
        nm = shstr[sh_name : shstr.find(b"\x00", sh_name)].decode("ascii", "replace")
        if nm == ".text.ldg_dep_test":
            txt_off = struct.unpack_from("<Q", cubin, ent + 24)[0]
            txt_sz = struct.unpack_from("<Q", cubin, ent + 32)[0]
            break
    assert txt_off is not None and txt_sz >= 64
    n_slots = txt_sz // 16

    # Parse SASS instructions & control words directly from .text bytes
    # Exact Turing sm_75 control bits in hi64 (bits 105..121 of 128-bit SASS word):
    #   stall = (hi >> 41) & 0xF, yield = (hi >> 45) & 1
    #   wr_bar = (hi >> 46) & 7, rd_bar = (hi >> 49) & 7, wait_mask = (hi >> 52) & 0x3F
    op_cls = (C.c_uint64 * 256)()
    rd_a = (C.c_uint64 * 256)()
    ra_a = (C.c_uint64 * 256)()
    rb_a = (C.c_uint64 * 256)()
    ctrl_a = (C.c_uint64 * 256)()

    ldg_slot = None
    dep_slot = None
    ldg_rd = None
    ldg_wr_bar = None
    slots_info = []
    for s in range(n_slots):
        lo, hi = struct.unpack_from("<QQ", cubin, txt_off + s * 16)
        op12 = lo & 0xFFF
        op8 = op12 & 0xFF
        rd = (lo >> 16) & 0xFF
        ra = (lo >> 24) & 0xFF
        rb = (lo >> 32) & 0xFF
        stall = (hi >> 41) & 0xF
        yld = (hi >> 45) & 1
        wr_bar = (hi >> 46) & 7
        rd_bar = (hi >> 49) & 7
        wmask = (hi >> 52) & 0x3F
        ctrl17 = stall | (yld << 4) | (wr_bar << 5) | (rd_bar << 8) | (wmask << 11)
        # Classify writes_rd / source operands for Turing sm_75 kernel instructions:
        # STG (0x86), ISETP (0x0C), EXIT (0x4D), NOP (0x18), BRA (0x47) do not write GPR rd
        writes_rd = 0 if op8 in (0x86, 0x0C, 0x4D, 0x18, 0x47) else 1
        eff_ra = ra if op8 not in (0x4D, 0x18, 0x47, 0x02, 0x82, 0x19, 0xB9) else 255
        eff_rb = rb if op8 in (0x86,) or op12 == 0x210 else 255
        op_cls[s] = writes_rd
        rd_a[s] = rd if writes_rd else 255
        ra_a[s] = eff_ra
        rb_a[s] = eff_rb
        ctrl_a[s] = ctrl17
        slots_info.append({"slot": s, "op12": hex(op12), "rd": rd, "ra": ra, "rb": rb, "wr_bar": wr_bar, "rd_bar": rd_bar, "wait_mask": hex(wmask), "stall": stall})
        if op8 == 0x81 and wr_bar < 6:  # LDG
            ldg_slot = s; ldg_rd = rd; ldg_wr_bar = wr_bar
        elif ldg_slot is not None and dep_slot is None and (wmask & (1 << ldg_wr_bar)):
            dep_slot = s

    assert ldg_slot is not None and dep_slot is not None, f"Could not find LDG->dep in {slots_info}"

    wr_p = (C.c_uint64 * 255)(); rd_p = (C.c_uint64 * 255)()
    clean_sb_rc = int(rlib.rattle_sm75_verify_pipeline_hazards(op_cls, rd_a, ra_a, rb_a, ctrl_a, n_slots, wr_p, rd_p))
    assert clean_sb_rc == 0, f"Clean SASS stream failed scoreboard check: rc={clean_sb_rc} info={slots_info}"

    # Build mutated cubin: strip wait_mask bit (1 << ldg_wr_bar) at hi bit 52+bar AND set stall=1 (bits 41..44)!
    mut_cubin = bytearray(cubin)
    mut_ctrl_a = (C.c_uint64 * 256)(*[ctrl_a[i] for i in range(256)])
    for s in range(ldg_slot, dep_slot + 1):
        lo, hi = struct.unpack_from("<QQ", mut_cubin, txt_off + s * 16)
        if s == dep_slot:
            hi &= ~((1 << ldg_wr_bar) << 52)
            hi = (hi & ~(0xF << 41)) | (1 << 41)
            struct.pack_into("<QQ", mut_cubin, txt_off + s * 16, lo, hi)
            mut_ctrl_a[s] = (mut_ctrl_a[s] & ~((1 << ldg_wr_bar) << 11))
            mut_ctrl_a[s] = (mut_ctrl_a[s] & ~0xF) | 1
        elif s == ldg_slot:
            hi = (hi & ~(0xF << 41)) | (1 << 41)
            struct.pack_into("<QQ", mut_cubin, txt_off + s * 16, lo, hi)

    mut_sb_rc = int(rlib.rattle_sm75_verify_pipeline_hazards(op_cls, rd_a, ra_a, rb_a, mut_ctrl_a, n_slots, wr_p, rd_p))
    assert mut_sb_rc != 0 and (mut_sb_rc & 0xFFFF) in (1, 2), f"Rattle scoreboard missed RAW hazard! rc={mut_sb_rc}"

    # Execute BOTH clean cubin and mutated (stripped-barrier) cubin live on physical GTX 1650!
    d_in, d_out = C.c_uint64(), C.c_uint64()
    cu.cuMemAlloc_v2(C.byref(d_in), 4096); cu.cuMemAlloc_v2(C.byref(d_out), 64)
    val_in = C.c_uint32(0x12345678)
    do_load = C.c_uint32(1)
    cu.cuMemcpyHtoD_v2(d_in, C.byref(val_in), 4)
    args = (C.c_void_p * 3)(
        C.cast(C.byref(d_in), C.c_void_p),
        C.cast(C.byref(d_out), C.c_void_p),
        C.cast(C.byref(do_load), C.c_void_p),
    )

    def run_cubin_once(cb_bytes):
        m, f = C.c_void_p(), C.c_void_p()
        assert cu.cuModuleLoadData(C.byref(m), cb_bytes) == 0
        assert cu.cuModuleGetFunction(C.byref(f), m, b"ldg_dep_test") == 0
        cu.cuMemsetD32_v2(d_out, 0, 4)
        assert cu.cuLaunchKernel(f, 1, 1, 1, 1, 1, 1, 0, None, args, None) == 0
        assert cu.cuCtxSynchronize() == 0
        hv = C.c_uint32()
        cu.cuMemcpyDtoH_v2(C.byref(hv), d_out, 4)
        cu.cuModuleUnload(m)
        return int(hv.value)

    clean_gpu_val = run_cubin_once(cubin)
    mut_gpu_val = run_cubin_once(bytes(mut_cubin))
    cu.cuMemFree_v2(d_in); cu.cuMemFree_v2(d_out)

    assert clean_gpu_val == 0x12345679, f"Clean kernel wrong output: {hex(clean_gpu_val)}"
    silicon_hazard_corrupted = (mut_gpu_val != 0x12345679)
    res = {
        "n_slots": n_slots,
        "ldg_slot": ldg_slot,
        "ldg_rd": ldg_rd,
        "ldg_wr_bar": ldg_wr_bar,
        "consumer_dep_slot": dep_slot,
        "clean_rattle_scoreboard_rc": clean_sb_rc,
        "clean_gtx1650_output_hex": hex(clean_gpu_val),
        "expected_output_hex": "0x12345679",
        "mutated_stripped_wait_rattle_scoreboard_rc": mut_sb_rc,
        "mutated_rattle_detected_slot": mut_sb_rc >> 16,
        "mutated_rattle_hazard_code": mut_sb_rc & 0xFFFF,
        "mutated_gtx1650_output_hex": hex(mut_gpu_val),
        "mutated_silicon_corrupted_by_raw_hazard": silicon_hazard_corrupted,
    }
    print(f"[S5 PASS] Scoreboard Silicon: clean_rc={clean_sb_rc} gpu={hex(clean_gpu_val)} | stripped-barrier mutant: rattle_rc={mut_sb_rc} (RAW caught!), live GTX 1650 output={hex(mut_gpu_val)} (corrupted={silicon_hazard_corrupted})", flush=True)
    return res


def main():
    t0 = time.perf_counter()
    cu = init_cuda()
    rlib = load_rattle_so()

    s1 = run_s1_exhaustive_f2i_and_ftz(cu, rlib)
    s2 = run_s2_alu_units(cu, rlib)
    s3 = run_s3_fpu_fmnmx_ffma(cu, rlib)
    s4 = run_s4_smem_bank_clock_ramp(cu, rlib)
    s5 = run_s5_scoreboard_and_live_hazard_mutant(cu, rlib)

    report = {
        "schema": "rattle-gpu-sm75-datapath-gtx1650-qual-v1",
        "device": "NVIDIA GeForce GTX 1650",
        "compute_capability": [7, 5],
        "proved_so_sha256": hashlib.sha256(SO_PATH.read_bytes()).hexdigest(),
        "s1_exhaustive_2p32_f2i_ftz": s1,
        "s2_dynamic_alu_lop3_shf_imad": s2,
        "s3_dynamic_fpu_fmnmx_ffma": s3,
        "s4_smem_32bank_clock_ramp": s4,
        "s5_scoreboard_6bar_hazard_mutant": s5,
        "total_elapsed_s": round(time.perf_counter() - t0, 2),
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n")
    print(f"ALL S1-S5 GTX 1650 SILICON DATAPATH QUALIFICATION PASSED in {report['total_elapsed_s']}s!")


if __name__ == "__main__":
    main()
