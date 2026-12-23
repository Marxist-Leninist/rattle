import array, hashlib, json, math, pathlib, random, statistics, struct, subprocess, time

table_bytes = pathlib.Path('exp-q16-table.u32le').read_bytes()
TABLE = struct.unpack('<3073I', table_bytes)

# Accuracy verification of worker_norm_fast Mode 1 vs exact-div and FP64
rng = random.Random(20261223)
rows = [[base + rng.randrange(0, 16 * 65536) for _ in range(1 + (i % 192))] for i, base in enumerate([rng.randrange(0, 10**9) for _ in range(2048)])]
buf1 = bytearray(table_bytes) + struct.pack('<II', 1, len(rows))
for r in rows:
    buf1 += struct.pack('<I', len(r)) + array.array('Q', r).tobytes()
p_exact = subprocess.run(['./worker_norm'], input=bytes(buf1), capture_output=True, timeout=30)
p_fast  = subprocess.run(['./worker_norm_fast'], input=bytes(buf1), capture_output=True, timeout=30)
assert p_exact.returncode == 0 and p_fast.returncode == 0
oe, of = array.array('I'), array.array('I')
oe.frombytes(p_exact.stdout); of.frombytes(p_fast.stdout)
assert len(oe) == len(of)

pos = 0
max_ulp_diff = 0
nonzero_ulp_diffs = 0
total_w = 0
max_l1_fast = 0.0
max_def_fast = 0
for r in rows:
    n = len(r)
    qe, de = list(oe[pos:pos+n]), oe[pos+n]
    qf, df = list(of[pos:pos+n]), of[pos+n]
    pos += n + 1
    assert sum(qf) + df == 65536 and sum(qf) <= 65536
    max_def_fast = max(max_def_fast, df)
    for a, b in zip(qe, qf):
        assert b <= a and (a - b) <= 1, (a, b)
        max_ulp_diff = max(max_ulp_diff, a - b)
        if a != b: nonzero_ulp_diffs += 1
        total_w += 1
    d_min = min(r)
    ex = [math.exp(-(d - d_min) / 65536.0) for d in r]
    tot = sum(ex)
    l1 = sum(abs(q / 65536.0 - e / tot) for q, e in zip(qf, ex))
    max_l1_fast = max(max_l1_fast, l1)

acc_report = {
    "rows": len(rows),
    "total_weights": total_w,
    "max_ulp_diff_recip_vs_exact_div": max_ulp_diff,
    "nonzero_ulp_diffs": nonzero_ulp_diffs,
    "max_deficit_fast_q16": max_def_fast,
    "max_l1_fast_vs_fp64": max_l1_fast,
    "worker_norm_fast_sha256": hashlib.sha256(pathlib.Path('worker_norm_fast').read_bytes()).hexdigest(),
}
print("ACC_FAST:", json.dumps(acc_report))

def make_payload(num_rows, n, val_dim, reps, seed):
    rng = random.Random(seed)
    dists = array.array('Q', [rng.randrange(0, 14 * 65536) for _ in range(num_rows * n)])
    vals = array.array('I', [rng.randint(0, 131072) for _ in range(num_rows * n * val_dim)]) if val_dim else array.array('I')
    buf = bytearray(table_bytes)
    buf += struct.pack('<IIIII', 3, num_rows, n, val_dim, reps)
    buf += dists.tobytes()
    if val_dim: buf += vals.tobytes()
    return bytes(buf)

def measure(bin_path, num_rows, n, val_dim, rlo, rhi, seed, trials=5):
    p_lo = make_payload(num_rows, n, val_dim, rlo, seed)
    p_hi = make_payload(num_rows, n, val_dim, rhi, seed)
    w = subprocess.run([bin_path], input=p_lo, capture_output=True, timeout=60)
    assert w.returncode == 0 and len(w.stdout) == 8
    chk_lo = struct.unpack('<Q', w.stdout)[0]
    deltas, chk_hi = [], None
    for _ in range(trials):
        t0 = time.perf_counter(); a = subprocess.run([bin_path], input=p_lo, capture_output=True, timeout=60)
        t1 = time.perf_counter(); b = subprocess.run([bin_path], input=p_hi, capture_output=True, timeout=60)
        t2 = time.perf_counter()
        assert a.returncode == 0 and b.returncode == 0
        ch = struct.unpack('<Q', b.stdout)[0]
        if chk_hi is None: chk_hi = ch
        else: assert chk_hi == ch
        deltas.append(max((t2 - t1) - (t1 - t0), 1e-9))
    med = statistics.median(deltas)
    elems = num_rows * (rhi - rlo) * n
    return {
        "median_s": round(med, 6),
        "min_s": round(min(deltas), 6),
        "max_s": round(max(deltas), 6),
        "ns_per_elem": round(med * 1e9 / elems, 3),
        "melems_per_s": round(elems / (med * 1e6), 3),
        "checksum_lo": chk_lo,
        "checksum_hi": chk_hi,
    }

cases = [
    ("norm_only_n16",       4096,  16,  0, 2, 162, 101),
    ("norm_only_n64",       4096,  64,  0, 2,  42, 102),
    ("norm_only_n128",      4096, 128,  0, 2,  22, 103),
    ("norm_only_n192",      4096, 192,  0, 2,  16, 104),
    ("gauss_attn_n64_d64",  1024,  64, 64, 1,  17, 201),
    ("gauss_attn_n192_d64", 1024, 192, 64, 1,   7, 202),
]

out = []
for label, nr, n, vd, rlo, rhi, seed in cases:
    r_fast = measure('./worker_norm_fast', nr, n, vd, rlo, rhi, seed)
    c_fast = measure('./bench_q16_recip_c_O3', nr, n, vd, rlo, rhi, seed)
    fp32   = measure('./bench_fp32_contig_O3', nr, n, vd, rlo, rhi, seed)
    assert r_fast["checksum_lo"] == c_fast["checksum_lo"], f"chk_lo mismatch {label}"
    assert r_fast["checksum_hi"] == c_fast["checksum_hi"], f"chk_hi mismatch {label}"
    row = {
        "case": label, "num_rows": nr, "width_n": n, "val_dim": vd, "delta_reps": rhi - rlo,
        "bit_exact_rattle_fast_vs_c_recip": True,
        "rattle_recip_q16": r_fast,
        "gcc_O3_recip_q16": c_fast,
        "gcc_O3_fp32_contig": fp32,
        "speedup_rattle_recip_vs_fp32": round(fp32["median_s"] / r_fast["median_s"], 3),
        "speedup_c_recip_vs_fp32": round(fp32["median_s"] / c_fast["median_s"], 3),
        "ratio_rattle_vs_c_recip": round(r_fast["median_s"] / c_fast["median_s"], 3),
    }
    out.append(row)
    print(f"{label:20s} | Rattle-recip: {r_fast['melems_per_s']:7.2f} Melem/s ({r_fast['ns_per_elem']:6.2f} ns) | GCC-O3-recip: {c_fast['melems_per_s']:7.2f} | GCC-O3-FP32: {fp32['melems_per_s']:7.2f} | Rattle/FP32={row['speedup_rattle_recip_vs_fp32']:.2f}x | C-recip/FP32={row['speedup_c_recip_vs_fp32']:.2f}x")

pathlib.Path('benchmark_fast_results.json').write_text(json.dumps({"accuracy": acc_report, "benchmarks": out}, indent=2))
