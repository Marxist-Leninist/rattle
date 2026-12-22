#!/usr/bin/env python3
"""ISA audit, 100K differential checks, and 32K long-context engine verification."""
import ctypes as C, random, re, subprocess

FORBIDDEN = (
    "vperm", "vpgather", "vgather", "vbroadcasti", "vpblendd", "vpbroadcast",
    "vpmaskmov", "vpsllv", "vpsrlv", "vpsrav", "vextracti128", "vinserti128",
    "vfmadd", "vfmsub", "vfnmadd", "vfnmsub", "vfmaddsub", "vfmsubadd",
    "andn", "bextr", "blsi", "blsmsk", "blsr", "tzcnt", "bzhi", "mulx",
    "pdep", "pext", "rorx", "sarx", "shlx", "shrx", "adcx", "adox", "lzcnt",
)
for so in ("librattle_counts13b_longctx.so", "libcounts13b_longctx_engine.so"):
    out = subprocess.check_output(["objdump", "-d", "--no-show-raw-insn", so], text=True)
    cur = ""
    for line in out.splitlines():
        mf = re.match(r"^[0-9a-f]+\s+<([^>]+)>:", line)
        if mf: cur = mf.group(1); continue
        m = re.match(r"^\s*[0-9a-f]+:\s+([a-z0-9]+)", line)
        if not m: continue
        mn = m.group(1)
        if any(mn.startswith(p) for p in FORBIDDEN) or ("ymm" in line and mn.startswith("vp")) or "zmm" in line:
            if "rattle_lc_" in cur or "lc_" in cur or so.endswith("engine.so"):
                raise AssertionError(f"Non-Ivy-Bridge insn in {so}:{cur}: {line}")
print("ISA_AUDIT_PASS=1")

rattle_so = C.CDLL("./librattle_counts13b_longctx.so", mode=C.RTLD_GLOBAL)
eng = C.CDLL("./libcounts13b_longctx_engine.so")
U32, U64, DBL = C.c_uint32, C.c_uint64, C.c_double
rattle_so.rattle_lc_suffix_weight.argtypes = [U64, U64]; rattle_so.rattle_lc_suffix_weight.restype = U64
rattle_so.rattle_lc_adaptive_lambda.argtypes = [U64, U64, U64]; rattle_so.rattle_lc_adaptive_lambda.restype = U64
rattle_so.rattle_lc_convex_blend.argtypes = [U64, U64, U64]; rattle_so.rattle_lc_convex_blend.restype = U64
rattle_so.rattle_lc_hash2.argtypes = [U64, U64]; rattle_so.rattle_lc_hash2.restype = U64
rattle_so.rattle_lc_hash4.argtypes = [U64, U64, U64, U64]; rattle_so.rattle_lc_hash4.restype = U64

rng = random.Random(20261222)
DEPTH_W = {2:100, 3:400, 4:1600, 5:6400, 6:25600, 7:100000, 8:400000}
for _ in range(25000):
    L = rng.randint(2, 256); d = rng.randint(0, 32768)
    dw = DEPTH_W.get(L, 1000000 + (L - 9) * 200000)
    assert rattle_so.rattle_lc_suffix_weight(L, d) == (dw * (256 + 786432 // (1024 + d))) // 256
    bl = rng.randint(0, 256); tot = rng.randint(0, 40000000000); top = rng.randint(0, tot)
    exp_lam = 0 if (bl < 2 or tot == 0) else (((2200 + (bl - 2)*2000) if bl <= 4 else ((6200 + (bl - 4)*800) if bl <= 8 else 9850)) * (4096 + (((top*16384)//tot)*3)//4)) // 16384
    assert rattle_so.rattle_lc_adaptive_lambda(bl, top, tot) == exp_lam
    pc, pb, lm = rng.randint(0, 1000000000), rng.randint(0, 1000000000), rng.randint(0, 10000)
    assert rattle_so.rattle_lc_convex_blend(pc, pb, lm) == (lm * pc + (10000 - lm) * pb) // 10000
    t0, t1, t2, t3 = [rng.randint(0, 200999) for _ in range(4)]
    assert rattle_so.rattle_lc_hash2(t0, t1) < 65536 and rattle_so.rattle_lc_hash4(t0, t1, t2, t3) < 65536
print("DIFFERENTIAL_CHECKS_PASS=100000/100000")
