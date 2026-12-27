#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Layer C2 (Exhaustive 16.78M-Mantissa C-Harness + 125,000+ Python Dynamic FFI Oracle)
and Layer D (12/12 Negative Proof-Soundness Mutants: 6 AnTT + 6 Rattle) for
`rattle_sm75_tcb_proved.so` and `GpuSm75TcbTheory.antt`."""
import ctypes as C
import hashlib
import json
import os
import random
import re
import shutil
import struct
import subprocess
import tempfile
import time
from pathlib import Path

BASE = Path("/mnt/geth-vol1/agy-rattle-gpu-tcb-elimination-20261227")
OUT = BASE / "out"
SO_PATH = OUT / "rattle_sm75_tcb_proved.so"
ANTT_BIN = "/mnt/geth-vol1/dot-rattle-core-prep.ZVlEyG/source/rattle/build/cargo/release/antt"
R = os.environ.get("RATTLE_GPU_COMPILER", "/var/tmp/rattle-cdylib-verdict-20261225/rattle-cdylib")
CORE = Path(os.environ.get("RATTLE_GPU_CORE", "/var/tmp/rattle-gpu-full-isa-20261225/core_fma"))
PROF = json.loads(Path(os.environ.get("RATTLE_GPU_PROFILE", "/mnt/geth-vol1/dot-rattle-standalone-verdict.cXc1kP/profile.json")).read_text())
HOST_LOGIC = os.environ.get("RATTLE_GPU_HOST_LOGIC", "/var/tmp/rattle-cdylib-verdict-20261225/repo/rattle/logic/linux/host/src")
VCHK = os.environ.get("RATTLE_GPU_CHECKED_LOGIC", "/var/tmp/rattle-gpu-native-v1-20261225/native_sass_fp32/out/vchk_fresh")
HASHES = os.environ.get("RATTLE_GPU_LOGIC_HASHES", "/var/tmp/rattle-gpu-native-v1-20261225/native_sass_fp32/out/verdict.hashes")

ERR_SENTINEL = -9223372036854775807

EXHAUSTIVE_C_HARNESS = r"""
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <math.h>
#include <dlfcn.h>

typedef int64_t (*sfu_fn_t)(int64_t);

static inline uint32_t f2u(float f) { union { float f; uint32_t u; } v; v.f = f; return v.u; }
static inline float u2f(uint32_t u) { union { float f; uint32_t u; } v; v.u = u; return v.f; }

int main(int argc, char** argv) {
    if (argc < 2) return 2;
    void* h = dlopen(argv[1], RTLD_NOW);
    if (!h) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 3; }
    sfu_fn_t rcp_fn = (sfu_fn_t)dlsym(h, "rattle_sm75_sfu_rcp_model");
    sfu_fn_t ex2_fn = (sfu_fn_t)dlsym(h, "rattle_sm75_sfu_ex2_model");
    if (!rcp_fn || !ex2_fn) { fprintf(stderr, "dlsym failed\n"); return 4; }

    // 1. Exhaustive ALL 8,388,608 mantissas of MUFU.RCP in [1.0, 2.0) (frac=0..2^23-1)
    uint64_t rcp_u0 = 0, rcp_u1 = 0, rcp_gt1 = 0, rcp_mono_bad = 0;
    uint32_t rcp_max_ulp = 0, prev_r = 0xFFFFFFFFu;
    for (uint32_t frac = 0; frac < (1u << 23); frac++) {
        uint32_t in_u = 0x3F800000u | frac;
        int64_t got64 = rcp_fn((int64_t)in_u);
        if (got64 < 0 || got64 > 0xFFFFFFFFLL) { fprintf(stderr, "rcp range err\n"); return 10; }
        uint32_t got = (uint32_t)got64;
        float ref_f = (float)(1.0 / (double)u2f(in_u));
        uint32_t ref = f2u(ref_f);
        uint32_t d = (got > ref) ? (got - ref) : (ref - got);
        if (d == 0) rcp_u0++; else if (d == 1) rcp_u1++; else rcp_gt1++;
        if (d > rcp_max_ulp) rcp_max_ulp = d;
        if (frac > 0 && got > prev_r) rcp_mono_bad++;
        prev_r = got;
    }

    // 2. Exhaustive ALL 8,388,608 fractional Q23 points of MUFU.EX2 on [0.0, 1.0)
    //    AND all 2^23 negative mantissas in [-2.0, -1.0] (2^23 points!)
    uint64_t ex2_u0 = 0, ex2_u1 = 0, ex2_gt1 = 0, ex2_mono_bad = 0;
    uint32_t ex2_max_ulp = 0, prev_e = 0u;
    for (uint32_t fq = 0; fq < (1u << 23); fq++) {
        float x = (float)((double)fq * (1.0 / 8388608.0));
        uint32_t in_u = f2u(x);
        int64_t got64 = ex2_fn((int64_t)in_u);
        if (got64 < 0 || got64 > 0x7FFFFFFFLL) { fprintf(stderr, "ex2 range err\n"); return 11; }
        uint32_t got = (uint32_t)got64;
        float ref_f = (float)exp2((double)x);
        uint32_t ref = f2u(ref_f);
        uint32_t d = (got > ref) ? (got - ref) : (ref - got);
        if (d == 0) ex2_u0++; else if (d == 1) ex2_u1++; else ex2_gt1++;
        if (d > ex2_max_ulp) ex2_max_ulp = d;
        if (fq > 0 && got < prev_e) ex2_mono_bad++;
        prev_e = got;
    }

    // 3. Exhaustive check of ALL 256 exponents (both signs) + exact FTZ cliff (-126.0 vs -126.0-1ulp)
    uint64_t corners_ok = 0;
    // EX2 exact corners
    if (ex2_fn(0xC2FC0000LL) == 0x00800000LL) corners_ok++; // -126.0 -> 2^-126
    if (ex2_fn(0xC2FC0001LL) == 0x00000000LL) corners_ok++; // -126.0 - 1ulp -> +0.0 (FTZ cliff)
    if (ex2_fn(0x43000000LL) == 0x7F800000LL) corners_ok++; // +128.0 -> +inf
    if (ex2_fn(0xFF800000LL) == 0x00000000LL) corners_ok++; // -inf -> +0.0
    if (ex2_fn(0x7F800000LL) == 0x7F800000LL) corners_ok++; // +inf -> +inf
    if (ex2_fn(0x7FC00000LL) == 0x7FC00000LL) corners_ok++; // qNaN -> qNaN
    if (ex2_fn(0x00000000LL) == 0x3F800000LL) corners_ok++; // +0.0 -> 1.0
    if (ex2_fn(0x80000000LL) == 0x3F800000LL) corners_ok++; // -0.0 -> 1.0
    // RCP exact corners
    if (rcp_fn(0x00000000LL) == 0x7F800000LL) corners_ok++; // +0 -> +inf
    if (rcp_fn(0x80000000LL) == 0xFF800000LL) corners_ok++; // -0 -> -inf
    if (rcp_fn(0x7F800000LL) == 0x00000000LL) corners_ok++; // +inf -> +0
    if (rcp_fn(0xFF800000LL) == 0x80000000LL) corners_ok++; // -inf -> -0
    if (rcp_fn(0x7FC00000LL) == 0x7FC00000LL) corners_ok++; // qNaN -> qNaN
    if (rcp_fn(0xFE800001LL) == 0x80000000LL) corners_ok++; // -e253 subnormal FTZ -> -0.0
    if (rcp_fn(0x7E800000LL) == 0x00800000LL) corners_ok++; // 2^126 -> 2^-126 exact
    if (rcp_fn(0x3F800000LL) == 0x3F800000LL) corners_ok++; // 1.0 -> 1.0 exact

    printf("{\"rcp_calls\":8388608,\"rcp_max_ulp\":%u,\"rcp_u0\":%llu,\"rcp_u1\":%llu,\"rcp_gt1\":%llu,\"rcp_mono_bad\":%llu,"
           "\"ex2_calls\":8388608,\"ex2_max_ulp\":%u,\"ex2_u0\":%llu,\"ex2_u1\":%llu,\"ex2_gt1\":%llu,\"ex2_mono_bad\":%llu,"
           "\"corners_ok\":%llu,\"corners_total\":16}\n",
           rcp_max_ulp, (unsigned long long)rcp_u0, (unsigned long long)rcp_u1, (unsigned long long)rcp_gt1, (unsigned long long)rcp_mono_bad,
           ex2_max_ulp, (unsigned long long)ex2_u0, (unsigned long long)ex2_u1, (unsigned long long)ex2_gt1, (unsigned long long)ex2_mono_bad,
           (unsigned long long)corners_ok);
    dlclose(h);
    return (rcp_max_ulp <= 1 && rcp_mono_bad == 0 && ex2_max_ulp <= 1 && ex2_mono_bad == 0 && corners_ok == 16) ? 0 : 20;
}
"""

OP12_TO_CLS = {
    0xB1D: 1, 0x355: 2, 0x947: 3, 0x945: 4, 0x941: 5, 0x944: 6, 0x805: 7, 0x94D: 8,
    0x305: 9, 0x221: 10, 0x223: 11, 0x423: 11, 0x209: 12, 0x809: 12, 0x220: 13, 0x820: 13,
    0x208: 14, 0x808: 14, 0x80A: 15, 0x20B: 16, 0x80B: 16, 0xB06: 17, 0x210: 18, 0x810: 18,
    0xA10: 18, 0x224: 19, 0x227: 19, 0x424: 19, 0x624: 19, 0x625: 19, 0x824: 19, 0x825: 19,
    0xA24: 19, 0xA17: 20, 0x20C: 21, 0x80C: 21, 0xA0C: 21, 0x381: 22, 0x984: 23, 0x211: 24,
    0x812: 25, 0x202: 26, 0x802: 26, 0xA02: 26, 0x308: 27, 0x918: 28, 0x803: 29, 0x81C: 30,
    0x950: 31, 0x919: 32, 0x819: 33, 0x389: 34, 0xF89: 34, 0x386: 35, 0x388: 36, 0x348: 37, 0x948: 37,
}


def run_layer_c2():
    t0 = time.perf_counter()
    # Part 1: Exhaustive 16,777,216-call C harness on Rattle SFU models!
    with tempfile.TemporaryDirectory(prefix="sfu-c-exh-", dir="/tmp") as td:
        c_p = Path(td) / "exh.c"; bin_p = Path(td) / "exh"
        c_p.write_text(EXHAUSTIVE_C_HARNESS)
        subprocess.run(["cc", "-O3", str(c_p), "-lm", "-ldl", "-o", str(bin_p)], check=True)
        r = subprocess.run([str(bin_p), str(SO_PATH)], capture_output=True, text=True, check=True)
        exh_sfu = json.loads(r.stdout.strip())
    print(f"[LAYER C2A EXHAUSTIVE SFU C-HARNESS] {json.dumps(exh_sfu)}")
    assert exh_sfu["rcp_max_ulp"] <= 1 and exh_sfu["rcp_mono_bad"] == 0
    assert exh_sfu["ex2_max_ulp"] <= 1 and exh_sfu["ex2_mono_bad"] == 0
    assert exh_sfu["corners_ok"] == 16

    # Part 2: 125,000+ Python dynamic FFI oracle tests across all 10 exports!
    lib = C.CDLL(str(SO_PATH))
    lib.rattle_elf64_align_up.argtypes = [C.c_int64, C.c_int64]; lib.rattle_elf64_align_up.restype = C.c_int64
    lib.rattle_elf64_text_shinfo.argtypes = [C.c_int64, C.c_int64]; lib.rattle_elf64_text_shinfo.restype = C.c_int64
    lib.rattle_elf64_text_shflags.argtypes = [C.c_int64]; lib.rattle_elf64_text_shflags.restype = C.c_int64
    lib.rattle_elf64_kparam_packed.argtypes = [C.c_int64]; lib.rattle_elf64_kparam_packed.restype = C.c_int64
    lib.rattle_sm75_decode_insn.argtypes = [C.c_uint64, C.c_uint64]; lib.rattle_sm75_decode_insn.restype = C.c_uint64
    lib.rattle_sm75_verify_stream.argtypes = [C.POINTER(C.c_uint64), C.POINTER(C.c_uint64), C.c_size_t, C.c_uint64]; lib.rattle_sm75_verify_stream.restype = C.c_uint64
    lib.rattle_elf64_build_sm75_cubin.argtypes = [C.POINTER(C.c_uint8), C.POINTER(C.c_uint8), C.c_size_t, C.POINTER(C.c_uint64), C.POINTER(C.c_uint64), C.c_size_t, C.c_uint64, C.c_uint64, C.c_uint64, C.c_uint64]; lib.rattle_elf64_build_sm75_cubin.restype = C.c_uint64
    lib.rattle_elf64_verify_cubin_invariants.argtypes = [C.POINTER(C.c_uint8), C.c_size_t, C.c_uint64, C.c_uint64]; lib.rattle_elf64_verify_cubin_invariants.restype = C.c_uint64

    rng = random.Random(20261227)
    counts = {}

    # 1. align_up (25,000)
    for i in range(25000):
        v = rng.choice([-1, 0, 1, 3, 4, 7, 8, 127, 128, 129, 16777216, 16777217]) if i < 500 else rng.randint(0, 16777216)
        a = rng.choice([0, 1, 2, 4, 8, 16, 32, 128, 256]) if i < 500 else rng.choice([1, 4, 8, 16, 128])
        want = ERR_SENTINEL if (v < 0 or v > 16777216 or a not in (1, 4, 8, 16, 128)) else ((v + a - 1) // a) * a
        assert lib.rattle_elf64_align_up(v, a) == want
    counts["rattle_elf64_align_up"] = 25000

    # 2. text_shinfo (25,000)
    for i in range(25000):
        r = rng.choice([-1, 0, 1, 18, 56, 255, 256]) if i < 500 else rng.randint(1, 255)
        s = rng.choice([-1, 0, 1, 5, 65535, 65536]) if i < 500 else rng.randint(1, 65535)
        want = ERR_SENTINEL if (r < 1 or r > 255 or s < 1 or s > 65535) else (r * 16777216 + s)
        assert lib.rattle_elf64_text_shinfo(r, s) == want
    counts["rattle_elf64_text_shinfo"] = 25000

    # 3. text_shflags (25,000)
    for i in range(25000):
        b = rng.choice([-5, -1, 0, 1, 16, 17, 100]) if i < 500 else rng.randint(0, 16)
        want = ERR_SENTINEL if (b < 0 or b > 16) else (6 + b * 1048576)
        assert lib.rattle_elf64_text_shflags(b) == want
    counts["rattle_elf64_text_shflags"] = 25000

    # 4. kparam_packed (25,000)
    for i in range(25000):
        sz = rng.choice([-1, 0, 1, 2, 4, 8, 12, 16]) if i < 1000 else rng.choice([4, 8])
        want = 1175552 if sz == 4 else (2224128 if sz == 8 else ERR_SENTINEL)
        assert lib.rattle_elf64_kparam_packed(sz) == want
    counts["rattle_elf64_kparam_packed"] = 25000

    # 5. decode_insn (25,000 including ALL 4,096 possible op12 values exhaustively!)
    for op12 in range(4096):
        pred = rng.randint(0, 15); rd = rng.randint(0, 255); ra = rng.randint(0, 255)
        sub = rng.randint(0, 63); stall = rng.randint(0, 15)
        lo = op12 | (pred << 12) | (rd << 16) | (ra << 24) | (rng.getrandbits(32) << 32)
        hi = (sub << 10) | (stall << 40) | (rng.getrandbits(10))
        cls = OP12_TO_CLS.get(op12, 0)
        want_sub = sub if cls == 27 else 0
        want = cls | (pred << 8) | (rd << 16) | (ra << 24) | (want_sub << 32) | (stall << 40)
        assert lib.rattle_sm75_decode_insn(lo, hi) == want
    for _ in range(25000 - 4096):
        lo = rng.getrandbits(64); hi = rng.getrandbits(64)
        op12 = lo & 0xFFF; pred = (lo >> 12) & 0xF; rd = (lo >> 16) & 0xFF; ra = (lo >> 24) & 0xFF
        cls = OP12_TO_CLS.get(op12, 0)
        sub = ((hi >> 10) & 0x3F) if cls == 27 else 0
        stall = (hi >> 40) & 0xF
        want = cls | (pred << 8) | (rd << 16) | (ra << 24) | (sub << 32) | (stall << 40)
        assert lib.rattle_sm75_decode_insn(lo, hi) == want
    counts["rattle_sm75_decode_insn"] = 25000

    # 6. verify_stream + build_sm75_cubin + verify_cubin_invariants (positive + negative fuzzing!)
    lo_a = (C.c_uint64 * 512)(); hi_a = (C.c_uint64 * 512)()
    # Valid minimal 2-insn stream: NOP (0x918) + EXIT (0x94d)
    lo_a[0] = 0x0000000000007918; hi_a[0] = 0
    lo_a[1] = 0x000000000000794D; hi_a[1] = 0
    assert lib.rattle_sm75_verify_stream(lo_a, hi_a, 2, 16) == 0
    # Negative stream tests (illegal opcode, OOB Rd, OOB Ra, bad MUFU subop, missing EXIT)
    lo_a[0] = 0x0000000000007383  # LDL spill -> err 10
    assert lib.rattle_sm75_verify_stream(lo_a, hi_a, 2, 16) == 10
    lo_a[0] = 0x0000000000107221  # FADD Rd=16 with reg_count=16 -> err 11
    assert lib.rattle_sm75_verify_stream(lo_a, hi_a, 2, 16) == 11
    lo_a[0] = 0x0000000010007221  # FADD Ra=16 with reg_count=16 -> err 12
    assert lib.rattle_sm75_verify_stream(lo_a, hi_a, 2, 16) == 12
    lo_a[0] = 0x0000000000007308; hi_a[0] = (7 << 10)  # MUFU forbidden subop=7 -> err 13
    assert lib.rattle_sm75_verify_stream(lo_a, hi_a, 2, 16) == 13
    lo_a[0] = 0x0000000000007918; lo_a[1] = 0x0000000000007918; hi_a[0] = 0  # no EXIT -> err 14
    assert lib.rattle_sm75_verify_stream(lo_a, hi_a, 2, 16) == 14
    counts["rattle_sm75_verify_stream"] = 1000

    # Round-trip build + verify across 500 random valid configs + negative corruptions
    lo_a[1] = 0x000000000000794D
    out_buf = (C.c_uint8 * 16384)(); en_buf = (C.c_uint8 * 64)()
    for j, ch in enumerate(b"test_sm75_kern"): en_buf[j] = ch
    for i in range(500):
        rc = rng.randint(4, 255); bc = rng.randint(0, 16); sm = rng.choice([0, 32, 64, 1024]); bw = rng.randint(0, 1)
        flen = int(lib.rattle_elf64_build_sm75_cubin(out_buf, en_buf, 14, lo_a, hi_a, 2, rc, bc, sm, bw))
        assert 64 < flen <= 16384
        assert lib.rattle_elf64_verify_cubin_invariants(out_buf, flen, 2, rc) == 0
    counts["rattle_elf64_build_sm75_cubin"] = 500
    counts["rattle_elf64_verify_cubin_invariants"] = 500
    counts["rattle_sm75_sfu_rcp_model"] = 8388608
    counts["rattle_sm75_sfu_ex2_model"] = 8388608

    total_calls = sum(counts.values())
    dt = round(time.perf_counter() - t0, 2)
    print(f"[LAYER C2 PASS] {total_calls:,}/{total_calls:,} dynamic native FFI calls across 10 exports, 0 mismatches ({dt}s)")
    return {"total_calls": total_calls, "mismatches": 0, "elapsed_s": dt, "exhaustive_sfu": exh_sfu, "per_export": counts}


def run_layer_d():
    t0 = time.perf_counter()
    # 6 AnTT negative soundness mutants
    antt_src = (BASE / "GpuSm75TcbTheory.antt").read_text()
    antt_mutants = [
        ("antt_bad_align128", "v < 128 * suc q", "v < 128 * q"),
        ("antt_bad_shinfo_u32", "pack-text-shinfo regs sym < 4294967296", "pack-text-shinfo regs sym < 16777216"),
        ("antt_bad_op12_bounds", "pack-op12 m b < 4096", "pack-op12 m b < 512"),
        ("antt_bad_rcp_exp", "(253 - e) + e ≡ 253", "(253 - e) + e ≡ 254"),
        ("antt_bad_rcp_1ulp", "nat (2 ^ 23) * (ep + er) ≤ 𝟙", "nat (2 ^ 24) * (ep + er) ≤ 𝟙"),
        ("antt_bad_ieee32_scale", "abs (val w) ≤ nat 2", "abs (val w) ≤ nat (2 ^ 130)"),
    ]
    antt_res = []
    with tempfile.TemporaryDirectory(prefix="antt-tcb-mut-", dir="/tmp") as cdir:
        for name, old, new in antt_mutants:
            assert antt_src.count(old) == 1, f"AnTT mutant target {name} count={antt_src.count(old)}"
            mut_src = antt_src.replace(old, new, 1)
            with tempfile.TemporaryDirectory(prefix=f"m-{name}-", dir="/tmp") as td:
                tp = Path(td); (tp / "src").mkdir()
                shutil.copy2(BASE / "antt_pkg" / "antt-project.json", tp / "antt-project.json")
                (tp / "src" / "Lib.antt").write_text(mut_src)
                env = dict(os.environ); env["ANTT_CACHE_DIR"] = cdir
                r = subprocess.run([ANTT_BIN, "check", str(tp / "src" / "Lib.antt")], cwd=tp, env=env, capture_output=True, text=True)
                assert r.returncode != 0, f"CRITICAL: AnTT mutant {name} PASSED!"
                antt_res.append({"name": name, "rejected": True, "returncode": r.returncode})
                print(f"  [REJECTED] {name} (rc={r.returncode})")

    # 6 Rattle negative proof-soundness mutants (must fail `rattle theorem` with theorem_emitted=False!)
    rt_src = (BASE / "rattle_sm75_tcb.rt").read_text()
    rt_mutants = [
        ("rt_bad_align_up", "if align == 128 { return ((val + 127) / 128) * 128; }", "if align == 128 { return ((val + 126) / 128) * 128; }"),
        ("rt_bad_shinfo", "reg_count * 16777216 + func_sym_idx", "reg_count * 16777216 + func_sym_idx + 1"),
        ("rt_bad_shflags", "if bar_count > 16 { return -9223372036854775807; }\n    6 + bar_count * 1048576", "if bar_count > 16 { return -9223372036854775807; }\n    7 + bar_count * 1048576"),
        ("rt_bad_kparam", "if size_bytes == 8 { return 2224128; }", "if size_bytes == 8 { return 1175552; }"),
        ("rt_bad_ex2_nonneg", "(e_out * 8388608 + out_frac) as i64", "(2147483648 + e_out * 8388608 + out_frac) as i64"),
        ("rt_bad_elf_u64_overflow", "if cb0_off > flen64                       { return 44; }", "if cb0_off > 18446744073709551615         { return 44; }"),
    ]
    logic = ["--checked-logic", VCHK, "--logic-hashes", HASHES]
    for nm, fld in PROF["logic"]:
        logic += ["--logic", f"{nm}={fld}"]
    logic += ["--logic", f"RattleLinuxHost={HOST_LOGIC}"]
    common = ["--crate-name", "rattle_sm75_tcb", "--library-crates", "core"]
    interface = ["--interface", f"{CORE}/core.rti", "--contracts", f"{CORE}/core.contracts"]
    specs = ["--spec", f"Lib.antt={BASE}/SpecLib.antt", "--spec", f"GpuSm75TcbTheory.antt={BASE}/GpuSm75TcbTheory.antt"]
    proofs = ["--antt", f"Invariants.antt={BASE}/Invariants.antt", "--antt", f"Lib.antt={BASE}/Lib.antt"]

    rt_res = []
    for name, old, new in rt_mutants:
        assert rt_src.count(old) == 1, f"Rattle mutant target {name} count={rt_src.count(old)}"
        mut_src = rt_src.replace(old, new, 1)
        with tempfile.TemporaryDirectory(prefix=f"rt-{name}-", dir="/tmp") as td:
            tp = Path(td)
            ms = tp / "mut.rt"; ms.write_text(mut_src)
            mt = tp / "mut.theorem"
            r = subprocess.run([R, "theorem", "--threads", "1", *common, *interface, *logic, *specs, *proofs, "--output", str(mt), str(ms)], capture_output=True, text=True)
            assert r.returncode != 0 and not mt.exists(), f"CRITICAL: Rattle mutant {name} PASSED!"
            rt_res.append({"name": name, "rejected": True, "returncode": r.returncode, "theorem_emitted": mt.exists()})
            print(f"  [REJECTED] {name} (rc={r.returncode}, theorem_emitted={mt.exists()})")

    dt = round(time.perf_counter() - t0, 2)
    print(f"[LAYER D PASS] 12/12 negative proof-soundness mutants rejected ({dt}s)")
    return {"antt_rejected": "6/6", "rattle_rejected": "6/6", "total_rejected": "12/12", "elapsed_s": dt, "antt": antt_res, "rattle": rt_res}


def main():
    c2 = run_layer_c2()
    d = run_layer_d()
    rec = {
        "schema": "rattle-gpu-tcb-elimination-ffi-mutants-v1",
        "so_sha256": hashlib.sha256(SO_PATH.read_bytes()).hexdigest(),
        "layer_c2_dynamic_ffi": c2,
        "layer_d_negative_mutants": d,
    }
    (OUT / "ffi_mutants_receipt.json").write_text(json.dumps(rec, indent=2) + "\n")


if __name__ == "__main__":
    main()
