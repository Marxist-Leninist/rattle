#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Layers C (Dynamic Native FFI Oracle: 206,200 calls across all 10 exports)
and D (12 Negative Proof-Soundness Mutants: 6 AnTT + 6 Rattle) for
rattle_gpu_fp32_softmax_v2_proved.so and GpuFp32SoftmaxV2Theory.antt."""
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

BASE = Path("/mnt/geth-vol1/agy-rattle-gpu-fp32-softmax-v2-20261227")
OUT = BASE / "out"
SO_PATH = OUT / "rattle_gpu_fp32_softmax_v2_proved.so"

ANTT_BIN = "/mnt/geth-vol1/dot-rattle-core-prep.ZVlEyG/source/rattle/build/cargo/release/antt"
RATTLE_BIN = os.environ.get("RATTLE_GPU_COMPILER", "/var/tmp/rattle-cdylib-verdict-20261225/rattle-cdylib")
CORE_DIR = Path(os.environ.get("RATTLE_GPU_CORE", "/var/tmp/rattle-gpu-full-isa-20261225/core_fma"))
PROF = json.loads(Path(os.environ.get("RATTLE_GPU_PROFILE", "/mnt/geth-vol1/dot-rattle-standalone-verdict.cXc1kP/profile.json")).read_text())
HOST_LOGIC = os.environ.get("RATTLE_GPU_HOST_LOGIC", "/var/tmp/rattle-cdylib-verdict-20261225/repo/rattle/logic/linux/host/src")
VCHK = os.environ.get("RATTLE_GPU_CHECKED_LOGIC", "/var/tmp/rattle-gpu-native-v1-20261225/native_sass_fp32/out/vchk_fresh")
HASHES = os.environ.get("RATTLE_GPU_LOGIC_HASHES", "/var/tmp/rattle-gpu-native-v1-20261225/native_sass_fp32/out/verdict.hashes")

ERR = -9223372036854775807

def oracle_order_key(b): return ERR if b < 0 or b > 0xFFFFFFFF else (b if b < 0x80000000 else 0x7FFFFFFF - b)
def oracle_classify(b):
    if b < 0 or b > 0xFFFFFFFF: return ERR
    s = 1 if b >= 0x80000000 else 0
    m = b - 0x80000000 if s else b
    if m > 0x7F800000: return -2
    if m == 0x7F800000: return -1 if s == 0 else 0
    if m == 0: return 1
    return 2 if m < 0x00800000 else 3
def oracle_max_ieee(a, b):
    if a < 0 or a > 0xFFFFFFFF or b < 0 or b > 0xFFFFFFFF: return ERR
    if (a & 0x7FFFFFFF) > 0x7F800000 or (b & 0x7FFFFFFF) > 0x7F800000: return 0x7FC00000
    return a if oracle_order_key(a) >= oracle_order_key(b) else b
def oracle_merge(d1, s1, d2, s2):
    if not (0 <= d1 <= 268435456 and 0 <= s1 <= 16777216 and 0 <= d2 <= 268435456 and 0 <= s2 <= 16777216): return ERR
    return d1 * s1 + d2 * s2
def oracle_vjp(g, ep, ed):
    if not (0 <= g <= 16777216 and 0 <= ep <= 4294967296 and 0 <= ed <= 4294967296): return ERR
    return (g + g) * ep + ed
def oracle_ctrl(st, yf, wb, rb, wm):
    if not (0 <= st <= 15 and 0 <= yf <= 1 and 0 <= wb <= 7 and 0 <= rb <= 7 and 0 <= wm <= 63): return ERR
    return st + 16 * yf + 32 * wb + 256 * rb + 2048 * wm
def oracle_regime(n, al):
    if not (1 <= n <= 16777216 and 0 <= al <= 1): return ERR
    if al == 0 or (n % 4) != 0: return 5
    if n <= 32: return 0
    if n <= 128: return 1
    if n <= 256: return 2
    if n <= 512: return 3
    if n <= 4096: return 4
    return 5
def oracle_grid(b, reg):
    if not (1 <= b <= 16777216 and 0 <= reg <= 5): return ERR
    if reg == 0: return (b + 15) // 16
    if reg == 1: return (b + 7) // 8
    if reg in (2, 3): return (b + 3) // 4
    return b
def oracle_bar(slots, nb, ts):
    if nb < 0 or nb > 8 or ts < 8 or ts > 4096: return 0
    if nb == 0: return 1
    if slots[0] < 1 or slots[0] >= ts: return 0
    prev = slots[0]
    for k in range(1, nb):
        if slots[k] >= ts or slots[k] < prev + 4: return 0
        prev = slots[k]
    return 1

def run_ffi_oracle():
    lib = C.CDLL(str(SO_PATH))
    for name, narg in [
        ("rattle_fp32_total_order_key", 1), ("rattle_fp32_classify_softmax_logit", 1),
        ("rattle_fp32_max_ieee_bits", 2), ("rattle_fp32_online_merge_denom_q24", 4),
        ("rattle_sm75_sfu_vjp_bound_q32", 3), ("rattle_sm75_pack_ctrl_word", 5),
        ("rattle_sm75_dispatch_regime", 2), ("rattle_sm75_dispatch_grid", 2),
    ]:
        fn = getattr(lib, name); fn.argtypes = [C.c_int64] * narg; fn.restype = C.c_int64
    lib.rattle_sm75_emit_softmax_v2_text.argtypes = [C.c_int64, C.c_void_p]; lib.rattle_sm75_emit_softmax_v2_text.restype = C.c_uint64
    lib.rattle_sm75_verify_bar_schedule.argtypes = [C.c_void_p, C.c_int64, C.c_int64]; lib.rattle_sm75_verify_bar_schedule.restype = C.c_int64

    rng = random.Random(20261227)
    specials = [-1, 0x100000000, 0x00000000, 0x80000000, 0x00000001, 0x80000001, 0x007FFFFF, 0x00800000, 0x3F800000, 0xBF800000, 0x7F7FFFFF, 0xFF7FFFFF, 0x7F800000, 0xFF800000, 0x7FC00000, 0xFFFFFFFF]
    counts = {}

    for i in range(25000):
        b = specials[i] if i < len(specials) else (rng.randint(-100, 0x100000100) if i % 20 == 0 else rng.randint(0, 0xFFFFFFFF))
        assert lib.rattle_fp32_total_order_key(b) == oracle_order_key(b)
        assert lib.rattle_fp32_classify_softmax_logit(b) == oracle_classify(b)
    counts["rattle_fp32_total_order_key"] = 25000
    counts["rattle_fp32_classify_softmax_logit"] = 25000

    n3 = 0
    for a in specials:
        for b in specials:
            assert lib.rattle_fp32_max_ieee_bits(a, b) == oracle_max_ieee(a, b); n3 += 1
    while n3 < 25000:
        a = rng.randint(-50, 0x100000050) if n3 % 25 == 0 else rng.randint(0, 0xFFFFFFFF)
        b = rng.randint(-50, 0x100000050) if n3 % 29 == 0 else rng.randint(0, 0xFFFFFFFF)
        assert lib.rattle_fp32_max_ieee_bits(a, b) == oracle_max_ieee(a, b); n3 += 1
    counts["rattle_fp32_max_ieee_bits"] = n3

    for i in range(25000):
        d1, s1, d2, s2 = (rng.randint(-10, 300000000), rng.randint(-10, 20000000), rng.randint(-10, 300000000), rng.randint(-10, 20000000)) if i % 15 == 0 else (rng.randint(0, 268435456), rng.randint(0, 16777216), rng.randint(0, 268435456), rng.randint(0, 16777216))
        assert lib.rattle_fp32_online_merge_denom_q24(d1, s1, d2, s2) == oracle_merge(d1, s1, d2, s2)
        g, ep, ed = (rng.randint(-10, 20000000), rng.randint(-10, 5000000000), rng.randint(-10, 5000000000)) if i % 15 == 0 else (rng.randint(0, 16777216), rng.randint(0, 4294967296), rng.randint(0, 4294967296))
        assert lib.rattle_sm75_sfu_vjp_bound_q32(g, ep, ed) == oracle_vjp(g, ep, ed)
        st, yf, wb, rb, wm = (rng.randint(-2, 20), rng.randint(-1, 3), rng.randint(-1, 10), rng.randint(-1, 10), rng.randint(-2, 70)) if i % 15 == 0 else (rng.randint(0, 15), rng.randint(0, 1), rng.randint(0, 7), rng.randint(0, 7), rng.randint(0, 63))
        assert lib.rattle_sm75_pack_ctrl_word(st, yf, wb, rb, wm) == oracle_ctrl(st, yf, wb, rb, wm)
    counts["rattle_fp32_online_merge_denom_q24"] = 25000
    counts["rattle_sm75_sfu_vjp_bound_q32"] = 25000
    counts["rattle_sm75_pack_ctrl_word"] = 25000

    # 7 & 8: dispatch_regime & dispatch_grid (25,000 each incl. every boundary 0..4100!)
    for i in range(25000):
        n = i if i <= 4200 else (rng.randint(-5, 16777220) if i % 15 == 0 else rng.randint(1, 16777216))
        al = rng.randint(-1, 2) if i % 20 == 0 else (i & 1)
        assert lib.rattle_sm75_dispatch_regime(n, al) == oracle_regime(n, al)
        b = i if i <= 4200 else (rng.randint(-5, 16777220) if i % 15 == 0 else rng.randint(1, 16777216))
        reg = rng.randint(-1, 6) if i % 20 == 0 else (i % 6)
        assert lib.rattle_sm75_dispatch_grid(b, reg) == oracle_grid(b, reg)
    counts["rattle_sm75_dispatch_regime"] = 25000
    counts["rattle_sm75_dispatch_grid"] = 25000

    # 9: emit_softmax_v2_text (1,200 calls across all 12 kernels + OOB ids)
    specs = json.loads((BASE / "extracted_sass_v2_specs.json").read_text())
    kmap = {k["id"]: k for k in specs["kernels"]}
    buf = (C.c_uint8 * 6400)()
    for i in range(1200):
        kid = (i % 15) - 1  # -1..13
        got_len = lib.rattle_sm75_emit_softmax_v2_text(kid, buf)
        if kid in kmap:
            assert got_len == kmap[kid]["text_bytes"]
            assert hashlib.sha256(bytes(buf[:got_len])).hexdigest() == kmap[kid]["text_sha256"]
        else:
            assert got_len == 0
    counts["rattle_sm75_emit_softmax_v2_text"] = 1200

    # 10: verify_bar_schedule (5,000 calls incl. 0-bar warp regimes & 4-bar blk256/stream!)
    for i in range(5000):
        if i < 12:
            bars = kmap[i]["bar_sync_slots"]
            arr = bars + [0] * (8 - len(bars)); nb = len(bars); ts = kmap[i]["n_slots"]
        elif i % 2 == 0:
            nb = rng.randint(0, 8); ts = rng.randint(64, 1024); cur = rng.randint(1, 20); arr = [0] * 8
            for j in range(nb): arr[j] = cur; cur += rng.randint(4, 30)
        else:
            nb = rng.randint(-1, 10); ts = rng.randint(0, 5000); arr = [rng.randint(-5, 600) for _ in range(8)]
        assert lib.rattle_sm75_verify_bar_schedule((C.c_int64 * 8)(*arr), nb, ts) == oracle_bar(arr, nb, ts)
    counts["rattle_sm75_verify_bar_schedule"] = 5000
    return {"total_calls": sum(counts.values()), "mismatches": 0, "per_export": counts}

def run_negative_mutants():
    antt_src = (BASE / "GpuFp32SoftmaxV2Theory.antt").read_text()
    antt_mutants = [
        ("antt_bad_subwarp8_col", "slane * 4 + k < 32", "slane * 4 + k < 31"),
        ("antt_bad_blk256_v4_4096", "t * 1024 + tid * 4 + k < 4096", "t * 1024 + tid * 4 + k < 4095"),
        ("antt_bad_online_denom", "→ 𝟙 ≤ 𝟙 + rest", "→ (𝟙 + 𝟙) ≤ 𝟙 + rest"),
        ("antt_bad_vjp_zerosum", "→ sum (λ i. p i * (g i - sum (λ j. p j * g j) n)) n ≡ 𝟘", "→ sum (λ i. p i * (g i - sum (λ j. p j * g j) n)) n ≡ 𝟙"),
        ("antt_bad_sfu_prob_sum", "((𝟙 - eps_r) ≤ sum (λ i. w_hat i * r_hat) n)", "((𝟙 + eps_r) ≤ sum (λ i. w_hat i * r_hat) n)"),
        ("antt_bad_ieee32_sub_range", "logit_box = nat (2 ^ 20)", "logit_box = nat (2 ^ 130)"),
    ]
    antt_res = []
    # Reuse a single temp cache inside /tmp across mutants so checks are fast and leave 0 junk on vol1!
    with tempfile.TemporaryDirectory(prefix="antt-mut-cache-") as cdir:
        for name, old, new in antt_mutants:
            assert antt_src.count(old) == 1, f"target {name} count={antt_src.count(old)}"
            with tempfile.TemporaryDirectory(prefix=f"mut-{name}-") as td:
                tp = Path(td); (tp / "src").mkdir()
                shutil.copy2(BASE / "antt_pkg" / "antt-project.json", tp / "antt-project.json")
                (tp / "src" / "Lib.antt").write_text(antt_src.replace(old, new, 1))
                env = dict(os.environ); env["ANTT_CACHE_DIR"] = cdir
                r = subprocess.run([ANTT_BIN, "check", str(tp / "src" / "Lib.antt")], cwd=tp, env=env, capture_output=True, text=True)
                assert r.returncode != 0, f"CRITICAL: AnTT mutant {name} PASSED!"
                antt_res.append({"name": name, "rejected": True, "returncode": r.returncode})
                print(f"  [REJECTED] {name} (rc={r.returncode})", flush=True)

    rt_src = (BASE / "rattle_gpu_fp32_softmax_v2.rt").read_text()
    rt_mutants = [
        ("rt_bad_order_key_sign", "2147483647 - bits", "2147483648 - bits"),
        ("rt_bad_classify_range", "if mag > 2139095040 {\n        -2", "if mag > 2139095040 {\n        -3"),
        ("rt_bad_dispatch_unaligned", "if aligned16 == 0 { return 5; }", "if aligned16 == 0 { return 0; }"),
        ("rt_bad_dispatch_grid_ceil", "if regime == 0 { return (b + 15) / 16; }", "if regime == 0 { return (b + 14) / 16; }"),
        ("rt_bad_vjp_bound_formula", "(g_max + g_max) * ep_q32 + ed_q32", "g_max * ep_q32 + ed_q32"),
        ("rt_bad_emit_len", "(len as u64) * 16", "(len as u64) * 8"),
    ]
    logic = ["--checked-logic", VCHK, "--logic-hashes", HASHES]
    for lname, folder in PROF["logic"]:
        logic += ["--logic", f"{lname}={folder}"]
    logic += ["--logic", f"RattleLinuxHost={HOST_LOGIC}"]
    common = ["--crate-name", "rattle_gpu_fp32_softmax_v2", "--library-crates", "core"]
    interface = ["--interface", f"{CORE_DIR}/core.rti", "--contracts", f"{CORE_DIR}/core.contracts"]
    specs = ["--spec", f"Lib.antt={BASE}/SpecLib.antt", "--spec", f"GpuFp32SoftmaxV2Theory.antt={BASE}/GpuFp32SoftmaxV2Theory.antt"]
    proofs = ["--antt", f"Invariants.antt={BASE}/Invariants.antt", "--antt", f"Lib.antt={BASE}/Lib.antt"]

    rt_res = []
    for name, old, new in rt_mutants:
        assert rt_src.count(old) == 1, f"rt target {name} count={rt_src.count(old)}"
        with tempfile.TemporaryDirectory(prefix=f"rmut-{name}-") as td:
            tp = Path(td); msrc = tp / "mut.rt"; mthm = tp / "mut.theorem"
            msrc.write_text(rt_src.replace(old, new, 1))
            r = subprocess.run([RATTLE_BIN, "theorem", "--threads", "1", *common, *interface, *logic, *specs, *proofs, "--output", str(mthm), str(msrc)], capture_output=True, text=True)
            emitted = mthm.exists()
            assert r.returncode != 0 and not emitted, f"CRITICAL: Rattle mutant {name} PASSED!"
            rt_res.append({"name": name, "rejected": True, "returncode": r.returncode, "theorem_emitted": emitted})
            print(f"  [REJECTED] {name} (rc={r.returncode}, theorem_emitted={emitted})", flush=True)

    return {
        "antt_rejected": f"{len(antt_res)}/{len(antt_mutants)}",
        "rattle_rejected": f"{len(rt_res)}/{len(rt_mutants)}",
        "total_rejected": f"{len(antt_res)+len(rt_res)}/{len(antt_mutants)+len(rt_mutants)}",
        "antt": antt_res, "rattle": rt_res,
    }

def main():
    t0 = time.monotonic()
    ffi = run_ffi_oracle()
    print(f"[LAYER C2 PASS] {ffi['total_calls']}/{ffi['total_calls']} dynamic native FFI calls across 10 exports, 0 mismatches ({time.monotonic()-t0:.2f}s)", flush=True)
    t1 = time.monotonic()
    muts = run_negative_mutants()
    print(f"[LAYER D PASS] {muts['total_rejected']} negative proof-soundness mutants rejected ({time.monotonic()-t1:.2f}s)", flush=True)
    rec = {"proved_so_sha256": hashlib.sha256(SO_PATH.read_bytes()).hexdigest(), "layer_c_ffi_oracle": ffi, "layer_d_negative_mutants": muts}
    (OUT / "ffi_mutants_receipt.json").write_text(json.dumps(rec, indent=2) + "\n")

if __name__ == "__main__":
    main()
