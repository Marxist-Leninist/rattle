#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Layers C (Dynamic Native FFI Oracle: 155,500 calls across all 8 exports)
and D (10 Negative Proof-Soundness Mutants: 5 AnTT + 5 Rattle) for
rattle_gpu_fp32_softmax_proved.so and GpuFp32SoftmaxTheory.antt."""
import ctypes as C
import hashlib
import json
import math
import os
import random
import shutil
import struct
import subprocess
import tempfile
import time
from pathlib import Path

BASE = Path("/mnt/geth-vol1/agy-rattle-gpu-fp32-softmax-20261226")
OUT = BASE / "out"
SO_PATH = OUT / "rattle_gpu_fp32_softmax_proved.so"

ANTT_BIN = "/mnt/geth-vol1/dot-rattle-core-prep.ZVlEyG/source/rattle/build/cargo/release/antt"
RATTLE_BIN = os.environ.get("RATTLE_GPU_COMPILER", "/var/tmp/rattle-cdylib-verdict-20261225/rattle-cdylib")
CORE_DIR = Path(os.environ.get("RATTLE_GPU_CORE", "/var/tmp/rattle-gpu-full-isa-20261225/core_fma"))
PROF = json.loads(Path(os.environ.get("RATTLE_GPU_PROFILE", "/mnt/geth-vol1/dot-rattle-standalone-verdict.cXc1kP/profile.json")).read_text())
HOST_LOGIC = os.environ.get("RATTLE_GPU_HOST_LOGIC", "/var/tmp/rattle-cdylib-verdict-20261225/repo/rattle/logic/linux/host/src")
VCHK = os.environ.get("RATTLE_GPU_CHECKED_LOGIC", "/var/tmp/rattle-gpu-native-v1-20261225/native_sass_fp32/out/vchk_fresh")
HASHES = os.environ.get("RATTLE_GPU_LOGIC_HASHES", "/var/tmp/rattle-gpu-native-v1-20261225/native_sass_fp32/out/verdict.hashes")

ERR = -9223372036854775807


def oracle_order_key(bits: int) -> int:
    if bits < 0 or bits > 0xFFFFFFFF:
        return ERR
    return bits if bits < 0x80000000 else (0x7FFFFFFF - bits)


def oracle_classify(bits: int) -> int:
    if bits < 0 or bits > 0xFFFFFFFF:
        return ERR
    sign = 1 if bits >= 0x80000000 else 0
    mag = bits - 0x80000000 if sign else bits
    if mag > 0x7F800000:
        return -2
    if mag == 0x7F800000:
        return -1 if sign == 0 else 0
    if mag == 0:
        return 1
    if mag < 0x00800000:
        return 2
    return 3


def oracle_max_ieee_bits(a: int, b: int) -> int:
    if a < 0 or a > 0xFFFFFFFF or b < 0 or b > 0xFFFFFFFF:
        return ERR
    if (a & 0x7FFFFFFF) > 0x7F800000 or (b & 0x7FFFFFFF) > 0x7F800000:
        return 0x7FC00000
    return a if oracle_order_key(a) >= oracle_order_key(b) else b


def oracle_online_merge(d1: int, s1: int, d2: int, s2: int) -> int:
    if d1 < 0 or d1 > 268435456 or s1 < 0 or s1 > 16777216 or d2 < 0 or d2 > 268435456 or s2 < 0 or s2 > 16777216:
        return ERR
    return d1 * s1 + d2 * s2


def oracle_vjp_bound(g_max: int, ep: int, ed: int) -> int:
    if g_max < 0 or g_max > 16777216 or ep < 0 or ep > 4294967296 or ed < 0 or ed > 4294967296:
        return ERR
    return (g_max + g_max) * ep + ed


def oracle_pack_ctrl(stall: int, yf: int, wb: int, rb: int, wm: int) -> int:
    if not (0 <= stall <= 15 and 0 <= yf <= 1 and 0 <= wb <= 7 and 0 <= rb <= 7 and 0 <= wm <= 63):
        return ERR
    return stall + 16 * yf + 32 * wb + 256 * rb + 2048 * wm


def oracle_bar_sched(slots, n_bars: int, text_slots: int) -> int:
    if n_bars < 1 or n_bars > 8 or text_slots < 8 or text_slots > 4096:
        return 0
    if slots[0] < 1 or slots[0] >= text_slots:
        return 0
    prev = slots[0]
    for k in range(1, n_bars):
        if slots[k] >= text_slots or slots[k] < prev + 4:
            return 0
        prev = slots[k]
    return 1


def run_ffi_oracle() -> dict:
    lib = C.CDLL(str(SO_PATH))
    lib.rattle_fp32_total_order_key.argtypes = [C.c_int64]
    lib.rattle_fp32_total_order_key.restype = C.c_int64
    lib.rattle_fp32_classify_softmax_logit.argtypes = [C.c_int64]
    lib.rattle_fp32_classify_softmax_logit.restype = C.c_int64
    lib.rattle_fp32_max_ieee_bits.argtypes = [C.c_int64, C.c_int64]
    lib.rattle_fp32_max_ieee_bits.restype = C.c_int64
    lib.rattle_fp32_online_merge_denom_q24.argtypes = [C.c_int64] * 4
    lib.rattle_fp32_online_merge_denom_q24.restype = C.c_int64
    lib.rattle_sm75_sfu_vjp_bound_q32.argtypes = [C.c_int64] * 3
    lib.rattle_sm75_sfu_vjp_bound_q32.restype = C.c_int64
    lib.rattle_sm75_pack_ctrl_word.argtypes = [C.c_int64] * 5
    lib.rattle_sm75_pack_ctrl_word.restype = C.c_int64
    lib.rattle_sm75_emit_softmax_text.argtypes = [C.c_int64, C.c_void_p]
    lib.rattle_sm75_emit_softmax_text.restype = C.c_uint64
    lib.rattle_sm75_verify_bar_schedule.argtypes = [C.c_void_p, C.c_int64, C.c_int64]
    lib.rattle_sm75_verify_bar_schedule.restype = C.c_int64

    rng = random.Random(20261226)
    specials = [
        -1, -100, 0x100000000, 0x1FFFFFFFF,
        0x00000000, 0x80000000, 0x00000001, 0x80000001, 0x007FFFFF, 0x807FFFFF,
        0x00800000, 0x80800000, 0x3F800000, 0xBF800000, 0x7F7FFFFF, 0xFF7FFFFF,
        0x7F800000, 0xFF800000, 0x7F800001, 0x7FC00000, 0x7FFFFFFF, 0xFFC00000, 0xFFFFFFFF,
    ]

    counts = {}

    # 1. total_order_key (25,000)
    n1 = 0
    for b in specials:
        assert lib.rattle_fp32_total_order_key(b) == oracle_order_key(b)
        n1 += 1
    while n1 < 25000:
        b = rng.randint(-1000, 0x100001000) if n1 % 20 == 0 else rng.randint(0, 0xFFFFFFFF)
        got = lib.rattle_fp32_total_order_key(b)
        assert got == oracle_order_key(b)
        n1 += 1
    counts["rattle_fp32_total_order_key"] = n1

    # 2. classify_softmax_logit (25,000) + cross-check with Python struct/math
    n2 = 0
    for b in specials:
        got = lib.rattle_fp32_classify_softmax_logit(b)
        assert got == oracle_classify(b)
        if 0 <= b <= 0xFFFFFFFF:
            fv = struct.unpack("<f", struct.pack("<I", b))[0]
            if math.isnan(fv):
                assert got == -2
            elif math.isinf(fv):
                assert got == (-1 if fv > 0 else 0)
            elif fv == 0.0:
                assert got == 1
            elif abs(fv) < 2.0**-126:
                assert got == 2
            else:
                assert got == 3
        n2 += 1
    while n2 < 25000:
        b = rng.randint(-1000, 0x100001000) if n2 % 20 == 0 else rng.randint(0, 0xFFFFFFFF)
        assert lib.rattle_fp32_classify_softmax_logit(b) == oracle_classify(b)
        n2 += 1
    counts["rattle_fp32_classify_softmax_logit"] = n2

    # 3. max_ieee_bits (25,000 including full 23x23 Cartesian special grid!)
    n3 = 0
    for a in specials:
        for b in specials:
            got = lib.rattle_fp32_max_ieee_bits(a, b)
            assert got == oracle_max_ieee_bits(a, b)
            n3 += 1
    while n3 < 25000:
        a = rng.randint(-100, 0x100000100) if n3 % 25 == 0 else rng.randint(0, 0xFFFFFFFF)
        b = rng.randint(-100, 0x100000100) if n3 % 29 == 0 else rng.randint(0, 0xFFFFFFFF)
        got = lib.rattle_fp32_max_ieee_bits(a, b)
        assert got == oracle_max_ieee_bits(a, b)
        if 0 <= a <= 0xFFFFFFFF and 0 <= b <= 0xFFFFFFFF:
            fa = struct.unpack("<f", struct.pack("<I", a))[0]
            fb = struct.unpack("<f", struct.pack("<I", b))[0]
            fg = struct.unpack("<f", struct.pack("<I", got))[0]
            if math.isnan(fa) or math.isnan(fb):
                assert got == 0x7FC00000
            elif fa == 0.0 and fb == 0.0:
                assert got == (0x00000000 if (a == 0 or b == 0) else 0x80000000)
            else:
                assert fg == max(fa, fb)
        n3 += 1
    counts["rattle_fp32_max_ieee_bits"] = n3

    # 4. online_merge_denom_q24 (25,000)
    n4 = 0
    for d1, s1, d2, s2 in [
        (0, 0, 0, 0), (268435456, 16777216, 268435456, 16777216),
        (-1, 1, 1, 1), (268435457, 1, 1, 1), (1, 16777217, 1, 1), (1, 1, -1, 1), (1, 1, 1, 16777217),
    ]:
        assert lib.rattle_fp32_online_merge_denom_q24(d1, s1, d2, s2) == oracle_online_merge(d1, s1, d2, s2)
        n4 += 1
    while n4 < 25000:
        if n4 % 15 == 0:
            d1, s1, d2, s2 = rng.randint(-10, 300000000), rng.randint(-10, 20000000), rng.randint(-10, 300000000), rng.randint(-10, 20000000)
        else:
            d1, s1, d2, s2 = rng.randint(0, 268435456), rng.randint(0, 16777216), rng.randint(0, 268435456), rng.randint(0, 16777216)
        assert lib.rattle_fp32_online_merge_denom_q24(d1, s1, d2, s2) == oracle_online_merge(d1, s1, d2, s2)
        n4 += 1
    counts["rattle_fp32_online_merge_denom_q24"] = n4

    # 5. sfu_vjp_bound_q32 (25,000)
    n5 = 0
    while n5 < 25000:
        if n5 % 15 == 0:
            g, ep, ed = rng.randint(-10, 20000000), rng.randint(-10, 5000000000), rng.randint(-10, 5000000000)
        else:
            g, ep, ed = rng.randint(0, 16777216), rng.randint(0, 4294967296), rng.randint(0, 4294967296)
        assert lib.rattle_sm75_sfu_vjp_bound_q32(g, ep, ed) == oracle_vjp_bound(g, ep, ed)
        n5 += 1
    counts["rattle_sm75_sfu_vjp_bound_q32"] = n5

    # 6. pack_ctrl_word (25,000)
    n6 = 0
    while n6 < 25000:
        if n6 % 15 == 0:
            st, yf, wb, rb, wm = rng.randint(-2, 20), rng.randint(-1, 3), rng.randint(-1, 10), rng.randint(-1, 10), rng.randint(-2, 70)
        else:
            st, yf, wb, rb, wm = rng.randint(0, 15), rng.randint(0, 1), rng.randint(0, 7), rng.randint(0, 7), rng.randint(0, 63)
        assert lib.rattle_sm75_pack_ctrl_word(st, yf, wb, rb, wm) == oracle_pack_ctrl(st, yf, wb, rb, wm)
        n6 += 1
    counts["rattle_sm75_pack_ctrl_word"] = n6

    # 7. emit_softmax_text (500 calls)
    specs = json.loads((BASE / "extracted_sass_specs.json").read_text())
    buf = (C.c_uint8 * 6400)()
    n7 = 0
    for i in range(500):
        k = i % 5 - 1  # -1, 0, 1, 2, 3
        got_len = lib.rattle_sm75_emit_softmax_text(k, buf)
        if k == 0:
            assert got_len == 6400 and hashlib.sha256(bytes(buf[:6400])).hexdigest() == specs["fwd"]["text_sha256"]
        elif k == 1:
            assert got_len == 3200 and hashlib.sha256(bytes(buf[:3200])).hexdigest() == specs["bwd"]["text_sha256"]
        else:
            assert got_len == 0
        n7 += 1
    counts["rattle_sm75_emit_softmax_text"] = n7

    # 8. verify_bar_schedule (5,000 calls)
    n8 = 0
    for i in range(5000):
        if i == 0:
            arr = [150, 226, 0, 0, 0, 0, 0, 0]; nb = 2; ts = 400
        elif i == 1:
            arr = [126, 140, 0, 0, 0, 0, 0, 0]; nb = 2; ts = 200
        elif i % 2 == 0:
            nb = rng.randint(1, 8)
            ts = rng.randint(64, 1024)
            cur = rng.randint(1, 20)
            arr = [0] * 8
            for j in range(nb):
                arr[j] = cur
                cur += rng.randint(4, 30)
        else:
            nb = rng.randint(-1, 10)
            ts = rng.randint(0, 5000)
            arr = [rng.randint(-5, 600) for _ in range(8)]
        c_arr = (C.c_int64 * 8)(*arr)
        assert lib.rattle_sm75_verify_bar_schedule(c_arr, nb, ts) == oracle_bar_sched(arr, nb, ts)
        n8 += 1
    counts["rattle_sm75_verify_bar_schedule"] = n8

    return {"total_calls": sum(counts.values()), "mismatches": 0, "per_export": counts}


def run_negative_mutants() -> dict:
    # 5 AnTT mutants
    antt_src = (BASE / "GpuFp32SoftmaxTheory.antt").read_text()
    antt_mutants = [
        ("antt_bad_warp_lane_bound", "lane-idx w l < 256", "lane-idx w l < 255"),
        ("antt_bad_online_denom", "→ 𝟙 ≤ 𝟙 + rest", "→ (𝟙 + 𝟙) ≤ 𝟙 + rest"),
        ("antt_bad_vjp_zerosum", "→ sum (λ i. p i * (g i - sum (λ j. p j * g j) n)) n ≡ 𝟘", "→ sum (λ i. p i * (g i - sum (λ j. p j * g j) n)) n ≡ 𝟙"),
        ("antt_bad_sfu_prob_sum", "((𝟙 - eps_r) ≤ sum (λ i. w_hat i * r_hat) n)", "((𝟙 + eps_r) ≤ sum (λ i. w_hat i * r_hat) n)"),
        ("antt_bad_ieee32_sub_range", "logit_box = nat (2 ^ 20)", "logit_box = nat (2 ^ 130)"),
    ]
    antt_res = []
    for name, old, new in antt_mutants:
        assert antt_src.count(old) == 1, f"AnTT mutant target {name} count={antt_src.count(old)}"
        tmp = Path(tempfile.mkdtemp(prefix=f"mut-{name}-", dir="/tmp"))
        (tmp / "src").mkdir()
        shutil.copy2(BASE / "antt_pkg" / "antt-project.json", tmp / "antt-project.json")
        (tmp / "src" / "Lib.antt").write_text(antt_src.replace(old, new, 1))
        env = dict(os.environ)
        env["ANTT_CACHE_DIR"] = str(BASE / "antt_cache")
        r = subprocess.run([ANTT_BIN, "check", str(tmp / "src" / "Lib.antt")], cwd=tmp, env=env, capture_output=True, text=True)
        shutil.rmtree(tmp, ignore_errors=True)
        assert r.returncode != 0, f"CRITICAL: AnTT mutant {name} unexpectedly PASSED!"
        antt_res.append({"name": name, "rejected": True, "returncode": r.returncode})
        print(f"  [REJECTED] {name} (rc={r.returncode})", flush=True)

    # 5 Rattle mutants
    rt_src = (BASE / "rattle_gpu_fp32_softmax.rt").read_text()
    rt_mutants = [
        ("rt_bad_order_key_sign", "2147483647 - bits", "2147483648 - bits"),
        ("rt_bad_classify_range", "if mag > 2139095040 {\n        -2", "if mag > 2139095040 {\n        -3"),
        ("rt_bad_online_merge_overflow", "if d1 > 268435456 { return -9223372036854775807; }", "if d1 > 9223372036854775800 { return -9223372036854775807; }"),
        ("rt_bad_vjp_bound_formula", "(g_max + g_max) * ep_q32 + ed_q32", "g_max * ep_q32 + ed_q32"),
        ("rt_bad_emit_len", "return 6400;", "return 6384;"),
    ]
    logic = ["--checked-logic", VCHK, "--logic-hashes", HASHES]
    for lname, folder in PROF["logic"]:
        logic += ["--logic", f"{lname}={folder}"]
    logic += ["--logic", f"RattleLinuxHost={HOST_LOGIC}"]
    common = ["--crate-name", "rattle_gpu_fp32_softmax", "--library-crates", "core"]
    interface = ["--interface", f"{CORE_DIR}/core.rti", "--contracts", f"{CORE_DIR}/core.contracts"]
    specs = ["--spec", f"Lib.antt={BASE}/SpecLib.antt", "--spec", f"GpuFp32SoftmaxTheory.antt={BASE}/GpuFp32SoftmaxTheory.antt"]
    proofs = ["--antt", f"Invariants.antt={BASE}/Invariants.antt", "--antt", f"Lib.antt={BASE}/Lib.antt"]

    rt_res = []
    for name, old, new in rt_mutants:
        assert rt_src.count(old) == 1, f"Rattle mutant target {name} count={rt_src.count(old)}"
        tmp = Path(tempfile.mkdtemp(prefix=f"rmut-{name}-", dir="/tmp"))
        msrc = tmp / "mut.rt"
        mthm = tmp / "mut.theorem"
        msrc.write_text(rt_src.replace(old, new, 1))
        r = subprocess.run(
            [RATTLE_BIN, "theorem", "--threads", "1", *common, *interface, *logic, *specs, *proofs, "--output", str(mthm), str(msrc)],
            capture_output=True, text=True,
        )
        emitted = mthm.exists()
        shutil.rmtree(tmp, ignore_errors=True)
        assert r.returncode != 0 and not emitted, f"CRITICAL: Rattle mutant {name} unexpectedly PASSED!"
        rt_res.append({"name": name, "rejected": True, "returncode": r.returncode, "theorem_emitted": emitted})
        print(f"  [REJECTED] {name} (rc={r.returncode}, theorem_emitted={emitted})", flush=True)

    return {
        "antt_rejected": f"{len(antt_res)}/{len(antt_mutants)}",
        "rattle_rejected": f"{len(rt_res)}/{len(rt_mutants)}",
        "total_rejected": f"{len(antt_res) + len(rt_res)}/{len(antt_mutants) + len(rt_mutants)}",
        "antt": antt_res,
        "rattle": rt_res,
    }


def main():
    t0 = time.monotonic()
    ffi = run_ffi_oracle()
    print(f"[LAYER C PASS] {ffi['total_calls']}/{ffi['total_calls']} dynamic native FFI calls, 0 mismatches ({time.monotonic()-t0:.2f}s)", flush=True)
    t1 = time.monotonic()
    muts = run_negative_mutants()
    print(f"[LAYER D PASS] {muts['total_rejected']} negative proof-soundness mutants rejected ({time.monotonic()-t1:.2f}s)", flush=True)
    rec = {
        "proved_so_sha256": hashlib.sha256(SO_PATH.read_bytes()).hexdigest(),
        "layer_c_ffi_oracle": ffi,
        "layer_d_negative_mutants": muts,
    }
    (OUT / "ffi_mutants_receipt.json").write_text(json.dumps(rec, indent=2) + "\n")


if __name__ == "__main__":
    main()
