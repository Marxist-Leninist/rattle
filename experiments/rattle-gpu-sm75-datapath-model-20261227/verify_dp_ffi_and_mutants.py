#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Layer C2 (Dynamic Native FFI Oracle across all 10 exports: 400,000+ calls, 0 mismatches)
and Layer D (12/12 Negative Proof-Soundness Mutants: 6 AnTT + 6 Rattle with theorem_emitted=False)
for `rattle_sm75_datapath_proved.so` and `GpuSm75DatapathTheory.antt`."""
import ctypes as C
import hashlib
import json
import os
import random
import shutil
import struct
import subprocess
import tempfile
import time
from pathlib import Path

BASE = Path("/mnt/geth-vol1/agy-rattle-gpu-sm75-datapath-model-20261227")
OUT = BASE / "out"
SO_PATH = OUT / "rattle_sm75_datapath_proved.so"
ANTT_BIN = "/mnt/geth-vol1/dot-rattle-core-prep.ZVlEyG/source/rattle/build/cargo/release/antt"
R = os.environ.get("RATTLE_GPU_COMPILER", "/var/tmp/rattle-cdylib-verdict-20261225/rattle-cdylib")
CORE = Path(os.environ.get("RATTLE_GPU_CORE", "/var/tmp/rattle-gpu-full-isa-20261225/core_fma"))
PROF = json.loads(Path(os.environ.get("RATTLE_GPU_PROFILE", "/mnt/geth-vol1/dot-rattle-standalone-verdict.cXc1kP/profile.json")).read_text())
HOST_LOGIC = os.environ.get("RATTLE_GPU_HOST_LOGIC", "/var/tmp/rattle-cdylib-verdict-20261225/repo/rattle/logic/linux/host/src")
VCHK = os.environ.get("RATTLE_GPU_CHECKED_LOGIC", "/var/tmp/rattle-gpu-native-v1-20261225/native_sass_fp32/out/vchk_fresh")
HASHES = os.environ.get("RATTLE_GPU_LOGIC_HASHES", "/var/tmp/rattle-gpu-native-v1-20261225/native_sass_fp32/out/verdict.hashes")

ERR_SENTINEL = -9223372036854775807


def ref_lop3(a, b, c, imm8):
    a &= 0xFFFFFFFF; b &= 0xFFFFFFFF; c &= 0xFFFFFFFF
    out = 0
    for bit in range(32):
        idx = (((a >> bit) & 1) << 2) | (((b >> bit) & 1) << 1) | ((c >> bit) & 1)
        if (imm8 >> idx) & 1:
            out |= (1 << bit)
    return out


def ref_shf(lo, hi, sh, mode):
    if mode > 3:
        return 0xFFFFFFFFFFFFFFFF
    lo &= 0xFFFFFFFF; hi &= 0xFFFFFFFF
    v = (hi << 32) | lo
    if mode == 0:
        s = sh & 31
        return ((v << s) >> 32) & 0xFFFFFFFF
    if mode == 1:
        s = 32 if sh >= 32 else sh
        return ((v << s) >> 32) & 0xFFFFFFFF
    if mode == 2:
        s = sh & 31
        return (v >> s) & 0xFFFFFFFF
    s = 32 if sh >= 32 else sh
    return (v >> s) & 0xFFFFFFFF


def ref_ftz(bits):
    if bits < 0 or bits > 0xFFFFFFFF:
        return ERR_SENTINEL
    return (bits & 0x80000000) if (bits & 0x7FFFFFFF) < 0x00800000 else bits


def ref_fmnmx(a, b, is_max):
    if a < 0 or a > 0xFFFFFFFF or b < 0 or b > 0xFFFFFFFF or is_max not in (0, 1):
        return ERR_SENTINEL
    an = (a & 0x7FFFFFFF) > 0x7F800000
    bn = (b & 0x7FFFFFFF) > 0x7F800000
    if an and bn: return 0x7FC00000
    if an: return b
    if bn: return a
    ka = a if a < 0x80000000 else (0x7FFFFFFF - a)
    kb = b if b < 0x80000000 else (0x7FFFFFFF - b)
    if is_max:
        return a if ka >= kb else b
    return a if ka <= kb else b


def ref_f2i_s32(bits):
    if bits < 0 or bits > 0xFFFFFFFF:
        return ERR_SENTINEL
    neg = bits >= 0x80000000
    mag = bits & 0x7FFFFFFF
    if mag > 0x7F800000:
        return 0
    exp = mag >> 23
    if exp < 127:
        return 0
    if exp >= 158:
        return -2147483648 if neg else 2147483647
    sig = 0x00800000 | (mag & 0x007FFFFF)
    k = exp - 127
    iv = (sig >> (23 - k)) if k <= 23 else (sig << (k - 23))
    return -iv if neg else iv


def ref_smem_conflicts(addrs, mask):
    banks = [set() for _ in range(32)]
    for l in range(32):
        if (mask >> l) & 1:
            w = addrs[l] // 4
            banks[w & 31].add(w)
    return max((len(s) for s in banks), default=0)


def ref_scoreboard(op_cls, rd, ra, rb, ctrl, n):
    if n == 0 or n > 256:
        return 6
    wr_p = [0] * 255
    rd_p = [0] * 255
    for i in range(n):
        c = ctrl[i]
        wb = (c >> 5) & 7
        rbar = (c >> 8) & 7
        wm = (c >> 11) & 63
        km = 63 - wm
        for r in range(255):
            wr_p[r] &= km
            rd_p[r] &= km
        d, a, b = rd[i], ra[i], rb[i]
        if d > 255 or a > 255 or b > 255:
            return (i << 16) | 5
        if a < 255 and wr_p[a] != 0:
            return (i << 16) | 1
        if b < 255 and wr_p[b] != 0:
            return (i << 16) | 2
        wrd = op_cls[i] & 1
        rw = (op_cls[i] >> 1) & 3
        nr = 4 if rw == 2 else (2 if rw == 1 else 1)
        if wrd and d < 255:
            for w in range(nr):
                if d + w < 255:
                    if wr_p[d + w] != 0: return (i << 16) | 3
                    if rd_p[d + w] != 0: return (i << 16) | 4
        if wb < 6 and wrd and d < 255:
            for w in range(nr):
                if d + w < 255:
                    wr_p[d + w] |= (1 << wb)
        if rbar < 6:
            if a < 255: rd_p[a] |= (1 << rbar)
            if b < 255: rd_p[b] |= (1 << rbar)
    return 0


def run_layer_c2():
    t0 = time.perf_counter()
    lib = C.CDLL(str(SO_PATH))
    lib.rattle_sm75_lop3_lut.argtypes = [C.c_uint64] * 4; lib.rattle_sm75_lop3_lut.restype = C.c_uint64
    lib.rattle_sm75_shf_funnel.argtypes = [C.c_uint64] * 4; lib.rattle_sm75_shf_funnel.restype = C.c_uint64
    lib.rattle_sm75_imad_wide_lo.argtypes = [C.c_uint64] * 3; lib.rattle_sm75_imad_wide_lo.restype = C.c_uint64
    lib.rattle_sm75_imad_wide_carry.argtypes = [C.c_uint64] * 3; lib.rattle_sm75_imad_wide_carry.restype = C.c_uint64
    lib.rattle_sm75_ftz_fp32.argtypes = [C.c_int64]; lib.rattle_sm75_ftz_fp32.restype = C.c_int64
    lib.rattle_sm75_fmnmx_fp32.argtypes = [C.c_int64] * 3; lib.rattle_sm75_fmnmx_fp32.restype = C.c_int64
    lib.rattle_sm75_f2i_s32_sat.argtypes = [C.c_int64]; lib.rattle_sm75_f2i_s32_sat.restype = C.c_int64
    lib.rattle_sm75_smem_swizzle_xor.argtypes = [C.c_int64, C.c_int64]; lib.rattle_sm75_smem_swizzle_xor.restype = C.c_int64
    lib.rattle_sm75_smem_bank_conflicts.argtypes = [C.POINTER(C.c_uint64), C.c_uint64]; lib.rattle_sm75_smem_bank_conflicts.restype = C.c_uint64
    lib.rattle_sm75_verify_pipeline_hazards.argtypes = [
        C.POINTER(C.c_uint64), C.POINTER(C.c_uint64), C.POINTER(C.c_uint64),
        C.POINTER(C.c_uint64), C.POINTER(C.c_uint64), C.c_size_t,
        C.POINTER(C.c_uint64), C.POINTER(C.c_uint64),
    ]
    lib.rattle_sm75_verify_pipeline_hazards.restype = C.c_uint64

    rng = random.Random(20261227)
    counts = {}

    # 1. LOP3: all 256 imm8 × 256 random/corner triples = 65,536 calls
    n = 0
    for imm in range(256):
        for k in range(256):
            a = rng.getrandbits(32) if k > 3 else [0, 0xFFFFFFFF, 0xAAAAAAAA, 0x55555555][k]
            b = rng.getrandbits(32) if k > 3 else [0, 0xFFFFFFFF, 0xCCCCCCCC, 0x33333333][k]
            c = rng.getrandbits(32) if k > 3 else [0, 0xFFFFFFFF, 0xF0F0F0F0, 0x0F0F0F0F][k]
            assert lib.rattle_sm75_lop3_lut(a, b, c, imm) == ref_lop3(a, b, c, imm)
            n += 1
    counts["rattle_sm75_lop3_lut"] = n

    # 2. SHF: 50,000 calls (all modes 0..5, shifts 0..70 + large shifts)
    n = 0
    for _ in range(50000):
        lo, hi = rng.getrandbits(32), rng.getrandbits(32)
        sh = rng.choice([0, 1, 7, 15, 16, 24, 31, 32, 33, 63, 64, rng.getrandbits(32)])
        mode = rng.choice([0, 1, 2, 3, 4, 99])
        assert lib.rattle_sm75_shf_funnel(lo, hi, sh, mode) == ref_shf(lo, hi, sh, mode)
        n += 1
    counts["rattle_sm75_shf_funnel"] = n

    # 3-4. IMAD.WIDE lo + carry: 50,000 calls each (incl. carry-out edges!)
    n = 0
    for k in range(50000):
        if k < 10:
            a, b, c = 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFFFFFFFFFF - k
        else:
            a, b, c = rng.getrandbits(32), rng.getrandbits(32), rng.getrandbits(64)
        exact = a * b + c
        lo = lib.rattle_sm75_imad_wide_lo(a, b, c)
        cy = lib.rattle_sm75_imad_wide_carry(a, b, c)
        assert lo == (exact & 0xFFFFFFFFFFFFFFFF) and cy == (exact >> 64)
        n += 1
    counts["rattle_sm75_imad_wide_lo"] = n
    counts["rattle_sm75_imad_wide_carry"] = n

    # 5. FTZ: 50,000 calls (all subnormal boundaries + corners + OOB)
    n = 0
    for k in range(50000):
        x = rng.choice([-1, 0x100000000, 0, 0x80000000, 1, 0x80000001, 0x007FFFFF, 0x807FFFFF, 0x00800000, 0x80800000, 0x7F800000, 0x7FC00000]) if k < 500 else rng.getrandbits(32)
        assert lib.rattle_sm75_ftz_fp32(x) == ref_ftz(x)
        n += 1
    counts["rattle_sm75_ftz_fp32"] = n

    # 6. FMNMX: 50,000 calls (incl. all NaN/±0/subnormal/OOB corners)
    corners = [0, 0x80000000, 1, 0x80000001, 0x007FFFFF, 0x00800000, 0x3F800000, 0xBF800000, 0x7F800000, 0xFF800000, 0x7FC00000, 0xFFC00000, 0x7F800001, -1, 0x100000000]
    n = 0
    for a in corners:
        for b in corners:
            for im in (0, 1, 2):
                assert lib.rattle_sm75_fmnmx_fp32(a, b, im) == ref_fmnmx(a, b, im)
                n += 1
    while n < 50000:
        a, b, im = rng.getrandbits(32), rng.getrandbits(32), rng.randint(0, 1)
        assert lib.rattle_sm75_fmnmx_fp32(a, b, im) == ref_fmnmx(a, b, im)
        n += 1
    counts["rattle_sm75_fmnmx_fp32"] = n

    # 7. F2I.S32.TRUNC: 100,000 calls (incl. all exponent transitions 125..160 + NaN + inf + OOB)
    n = 0
    for exp in range(0, 256):
        for s in (0, 1):
            for frac in (0, 1, 0x400000, 0x7FFFFF):
                bits = (s << 31) | (exp << 23) | frac
                assert lib.rattle_sm75_f2i_s32_sat(bits) == ref_f2i_s32(bits)
                n += 1
    for oob in (-100, -1, 0x100000000, 1 << 40):
        assert lib.rattle_sm75_f2i_s32_sat(oob) == ERR_SENTINEL
        n += 1
    while n < 100000:
        bits = rng.getrandbits(32)
        assert lib.rattle_sm75_f2i_s32_sat(bits) == ref_f2i_s32(bits)
        n += 1
    counts["rattle_sm75_f2i_s32_sat"] = n

    # 8. SMEM XOR swizzle: exhaustive 32x32 + involution + OOB = 2,100 calls
    n = 0
    for r in range(32):
        row_set = set()
        for c in range(32):
            v = lib.rattle_sm75_smem_swizzle_xor(r, c)
            assert v == (r ^ c)
            assert lib.rattle_sm75_smem_swizzle_xor(r, v) == c
            row_set.add(v)
            n += 2
        assert len(row_set) == 32
    for bad in [(-1, 0), (32, 0), (0, -1), (0, 32)]:
        assert lib.rattle_sm75_smem_swizzle_xor(*bad) == ERR_SENTINEL
        n += 1
    counts["rattle_sm75_smem_swizzle_xor"] = n

    # 9. SMEM 32-bank conflict counter: 2,000 warp access patterns
    n = 0
    for k in range(2000):
        if k == 0:
            addrs, mask = [i * 4 for i in range(32)], 0xFFFFFFFF
        elif k == 1:
            addrs, mask = [0] * 32, 0xFFFFFFFF
        elif k == 2:
            addrs, mask = [i * 128 for i in range(32)], 0xFFFFFFFF
        elif k == 3:
            addrs, mask = [(i * 32 + (i ^ 5)) * 4 for i in range(32)], 0xFFFFFFFF
        else:
            addrs = [rng.randint(0, 511) * 4 for _ in range(32)]
            mask = rng.getrandbits(32)
        arr = (C.c_uint64 * 32)(*addrs)
        assert lib.rattle_sm75_smem_bank_conflicts(arr, mask) == ref_smem_conflicts(addrs, mask)
        n += 1
    counts["rattle_sm75_smem_bank_conflicts"] = n

    # 10. 6-barrier scoreboard pipeline hazard verifier: 2,000 random + directed RAW/WAR/WAW/clean streams
    n = 0
    wr_p = (C.c_uint64 * 255)(); rd_p = (C.c_uint64 * 255)()
    for k in range(2000):
        ln = rng.randint(1, 32) if k >= 6 else [0, 257, 4, 4, 4, 4][k]
        op = [0] * 256; rd = [255] * 256; ra = [255] * 256; rb = [255] * 256; ct = [0] * 256
        if k == 2:  # Directed clean LDG(B0)->wait(B0)->IADD3
            op[0] = 1; rd[0] = 4; ra[0] = 2; ct[0] = (0 << 5) | (7 << 8)
            op[1] = 1; rd[1] = 5; ra[1] = 4; ct[1] = (7 << 5) | (7 << 8) | (1 << 11)
        elif k == 3:  # Directed RAW hazard on Ra
            op[0] = 1; rd[0] = 4; ra[0] = 2; ct[0] = (0 << 5) | (7 << 8)
            op[1] = 1; rd[1] = 5; ra[1] = 4; ct[1] = (7 << 5) | (7 << 8)
        elif k == 4:  # Directed WAW hazard on Rd
            op[0] = 1; rd[0] = 4; ra[0] = 2; ct[0] = (1 << 5) | (7 << 8)
            op[1] = 1; rd[1] = 4; ra[1] = 3; ct[1] = (7 << 5) | (7 << 8)
        elif k == 5:  # Directed WAR hazard on Rd (STG rd_bar=B2 reading R6 -> overwrite R6 without wait)
            op[0] = 0; rd[0] = 255; ra[0] = 2; rb[0] = 6; ct[0] = (7 << 5) | (2 << 8)
            op[1] = 1; rd[1] = 6; ra[1] = 255; rb[1] = 255; ct[1] = (7 << 5) | (7 << 8)
        else:
            for i in range(min(ln, 256)):
                op[i] = rng.choice([0, 1, 3, 5])
                rd[i] = rng.choice([rng.randint(0, 15), 255])
                ra[i] = rng.choice([rng.randint(0, 15), 255])
                rb[i] = rng.choice([rng.randint(0, 15), 255])
                wb = rng.choice([0, 1, 2, 7, 7, 7])
                rbar = rng.choice([3, 4, 7, 7, 7])
                wm = rng.choice([0, 1, 2, 7, 63])
                ct[i] = (wb << 5) | (rbar << 8) | (wm << 11)
        got = lib.rattle_sm75_verify_pipeline_hazards(
            (C.c_uint64 * 256)(*op), (C.c_uint64 * 256)(*rd), (C.c_uint64 * 256)(*ra),
            (C.c_uint64 * 256)(*rb), (C.c_uint64 * 256)(*ct), ln, wr_p, rd_p
        )
        want = ref_scoreboard(op, rd, ra, rb, ct, ln)
        assert got == want, f"Scoreboard mismatch at k={k}: got={got} want={want}"
        n += 1
    counts["rattle_sm75_verify_pipeline_hazards"] = n

    total = sum(counts.values())
    dt = round(time.perf_counter() - t0, 2)
    print(f"[LAYER C2 PASS] {total:,}/{total:,} dynamic native FFI calls across 10 exports, 0 mismatches ({dt}s)", flush=True)
    return {"total_calls": total, "mismatches": 0, "elapsed_s": dt, "per_export": counts}


def run_layer_d():
    t0 = time.perf_counter()
    antt_src = (BASE / "GpuSm75DatapathTheory.antt").read_text()
    antt_mutants = [
        ("antt_bad_lop3_imm8", "pack-imm8 t0 t1 t2 t3 t4 t5 t6 t7 ≤ 255", "pack-imm8 t0 t1 t2 t3 t4 t5 t6 t7 ≤ 127"),
        ("antt_bad_lop3_and", "→ lop3-eval-bits 0 0 0 0 0 0 1 1 a b c ≡ bit-and a b", "→ lop3-eval-bits 0 0 0 0 0 0 1 0 a b c ≡ bit-and a b"),
        ("antt_bad_imad_carry", "→ carry ≤ 1", "→ carry ≤ 0"),
        ("antt_bad_fmnmx_zero", "f32-ord-key 1 0 < f32-ord-key 0 0", "f32-ord-key 0 0 < f32-ord-key 1 0"),
        ("antt_bad_smem_xor5", "b5-val (xor1 c0 r0) (xor1 c1 r1) (xor1 c2 r2) (xor1 c3 r3) (xor1 c4 r4) < 32", "b5-val (xor1 c0 r0) (xor1 c1 r1) (xor1 c2 r2) (xor1 c3 r3) (xor1 c4 r4) < 16"),
        ("antt_bad_ctrl17", "pack-ctrl17 s y wr rd wm < 131072", "pack-ctrl17 s y wr rd wm < 65536"),
    ]
    antt_res = []
    with tempfile.TemporaryDirectory(prefix="antt-dp-mut-", dir="/tmp") as cdir:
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
                print(f"  [REJECTED] {name} (rc={r.returncode})", flush=True)

    rt_src = (BASE / "rattle_sm75_datapath.rt").read_text()
    rt_mutants = [
        ("rt_bad_lop3_bound", "(t0 | t1 | t2 | t3 | t4 | t5 | t6 | t7) % 4294967296", "(t0 | t1 | t2 | t3 | t4 | t5 | t6 | t7) + 4294967296"),
        ("rt_bad_shf_sentinel", "if mode > 3 { return 18446744073709551615; }", "if mode > 3 { return 0; }"),
        ("rt_bad_imad_carry", "if c > rem { 1 } else { 0 }", "if c > rem { 2 } else { 0 }"),
        ("rt_bad_f2i_sat_hi", "return 2147483647;", "return 2147483648;"),
        ("rt_bad_swizzle_range", "(((row as u64) ^ (col as u64)) % 32) as i64", "((((row as u64) ^ (col as u64)) % 32) + 32) as i64"),
        ("rt_bad_scoreboard_oob", "if n_insns > 256  { return 6; }", "if n_insns > 300  { return 6; }"),
    ]
    logic = ["--checked-logic", VCHK, "--logic-hashes", HASHES]
    for nm, fld in PROF["logic"]:
        logic += ["--logic", f"{nm}={fld}"]
    logic += ["--logic", f"RattleLinuxHost={HOST_LOGIC}"]
    common = ["--crate-name", "rattle_sm75_datapath", "--library-crates", "core"]
    interface = ["--interface", f"{CORE}/core.rti", "--contracts", f"{CORE}/core.contracts"]
    specs = ["--spec", f"Lib.antt={BASE}/SpecLib.antt", "--spec", f"GpuSm75DatapathTheory.antt={BASE}/GpuSm75DatapathTheory.antt"]
    proofs = ["--antt", f"Invariants.antt={BASE}/Invariants.antt", "--antt", f"Lib.antt={BASE}/Lib.antt"]

    rt_res = []
    for name, old, new in rt_mutants:
        assert rt_src.count(old) == 1, f"Rattle mutant target {name} count={rt_src.count(old)}"
        mut_src = rt_src.replace(old, new, 1)
        with tempfile.TemporaryDirectory(prefix=f"rt-{name}-", dir="/tmp") as td:
            tp = Path(td)
            ms = tp / "mut.rt"; ms.write_text(mut_src)
            mt = tp / "mut.theorem"
            r = subprocess.run([R, "theorem", "--threads", "2", *common, *interface, *logic, *specs, *proofs, "--output", str(mt), str(ms)], capture_output=True, text=True)
            assert r.returncode != 0 and not mt.exists(), f"CRITICAL: Rattle mutant {name} PASSED!"
            rt_res.append({"name": name, "rejected": True, "returncode": r.returncode, "theorem_emitted": mt.exists()})
            print(f"  [REJECTED] {name} (rc={r.returncode}, theorem_emitted={mt.exists()})", flush=True)

    dt = round(time.perf_counter() - t0, 2)
    print(f"[LAYER D PASS] 12/12 negative proof-soundness mutants rejected ({dt}s)", flush=True)
    return {"antt_rejected": "6/6", "rattle_rejected": "6/6", "total_rejected": "12/12", "elapsed_s": dt, "antt": antt_res, "rattle": rt_res}


def main():
    c2 = run_layer_c2()
    d = run_layer_d()
    rec = {
        "schema": "rattle-gpu-sm75-datapath-ffi-mutants-v1",
        "so_sha256": hashlib.sha256(SO_PATH.read_bytes()).hexdigest(),
        "layer_c2_dynamic_ffi": c2,
        "layer_d_negative_mutants": d,
    }
    (OUT / "ffi_mutants_receipt.json").write_text(json.dumps(rec, indent=2) + "\n")


if __name__ == "__main__":
    main()
