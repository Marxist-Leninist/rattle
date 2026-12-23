import array, hashlib, json, pathlib, random, statistics, struct, subprocess, time

table_bytes = pathlib.Path('exp-q16-table.u32le').read_bytes()

def make_payload(num_rows, n, val_dim, reps, seed):
    rng = random.Random(seed)
    dists = array.array('Q', [rng.randrange(0, 14 * 65536) for _ in range(num_rows * n)])
    vals = array.array('I', [rng.randint(0, 131072) for _ in range(num_rows * n * val_dim)]) if val_dim else array.array('I')
    buf = bytearray(table_bytes)
    buf += struct.pack('<IIIII', 3, num_rows, n, val_dim, reps)
    buf += dists.tobytes()
    if val_dim:
        buf += vals.tobytes()
    return bytes(buf)

def measure_binary(bin_path, num_rows, n, val_dim, reps_lo, reps_hi, seed, trials=5):
    p_lo = make_payload(num_rows, n, val_dim, reps_lo, seed)
    p_hi = make_payload(num_rows, n, val_dim, reps_hi, seed)
    # Warmup
    r_w = subprocess.run([bin_path], input=p_lo, capture_output=True, timeout=60)
    assert r_w.returncode == 0 and len(r_w.stdout) == 8, (bin_path, r_w.returncode)
    chk_lo = struct.unpack('<Q', r_w.stdout)[0]

    deltas = []
    chk_hi = None
    for _ in range(trials):
        t0 = time.perf_counter()
        a = subprocess.run([bin_path], input=p_lo, capture_output=True, timeout=60)
        t1 = time.perf_counter()
        b = subprocess.run([bin_path], input=p_hi, capture_output=True, timeout=60)
        t2 = time.perf_counter()
        assert a.returncode == 0 and b.returncode == 0
        c_hi = struct.unpack('<Q', b.stdout)[0]
        if chk_hi is None:
            chk_hi = c_hi
        else:
            assert chk_hi == c_hi
        dt = (t2 - t1) - (t1 - t0)
        deltas.append(max(dt, 1e-9))

    d_reps = reps_hi - reps_lo
    med_dt = statistics.median(deltas)
    total_rows = num_rows * d_reps
    total_elems = total_rows * n
    ns_per_elem = (med_dt * 1e9) / total_elems
    melems_per_s = total_elems / (med_dt * 1e6)
    krows_per_s = total_rows / (med_dt * 1e3)
    return {
        "median_s": round(med_dt, 6),
        "min_s": round(min(deltas), 6),
        "max_s": round(max(deltas), 6),
        "ns_per_elem": round(ns_per_elem, 3),
        "melems_per_s": round(melems_per_s, 3),
        "krows_per_s": round(krows_per_s, 3),
        "checksum_lo": chk_lo,
        "checksum_hi": chk_hi,
    }

cases = [
    # (label, num_rows, n, val_dim, reps_lo, reps_hi, seed)
    ("norm_only_n16",   4096,  16,  0, 2, 162, 101),
    ("norm_only_n64",   4096,  64,  0, 2,  42, 102),
    ("norm_only_n128",  4096, 128,  0, 2,  22, 103),
    ("norm_only_n192",  4096, 192,  0, 2,  16, 104),
    ("gauss_attn_n64_d64",  1024,  64, 64, 1, 11, 201),
    ("gauss_attn_n192_d64", 1024, 192, 64, 1,  5, 202),
]

results = []
for label, num_rows, n, val_dim, rlo, rhi, seed in cases:
    m_rattle = measure_binary('./worker_norm', num_rows, n, val_dim, rlo, rhi, seed)
    m_c_q16  = measure_binary('./bench_q16_c_O3', num_rows, n, val_dim, rlo, rhi, seed)
    m_fp32   = measure_binary('./bench_fp32_O3', num_rows, n, val_dim, rlo, rhi, seed)
    assert m_rattle["checksum_lo"] == m_c_q16["checksum_lo"], f"checksum_lo mismatch on {label}"
    assert m_rattle["checksum_hi"] == m_c_q16["checksum_hi"], f"checksum_hi mismatch on {label}"

    row = {
        "case": label,
        "num_rows": num_rows,
        "width_n": n,
        "val_dim": val_dim,
        "delta_reps": rhi - rlo,
        "bit_exact_rattle_vs_c_q16": True,
        "rattle_q16": m_rattle,
        "gcc_O3_q16": m_c_q16,
        "gcc_O3_fp32_expf": m_fp32,
        "speedup_rattle_vs_fp32": round(m_fp32["median_s"] / m_rattle["median_s"], 3),
        "speedup_c_q16_vs_fp32": round(m_fp32["median_s"] / m_c_q16["median_s"], 3),
        "ratio_rattle_vs_c_q16": round(m_rattle["median_s"] / m_c_q16["median_s"], 3),
    }
    results.append(row)
    print(f"{label:20s} | Rattle Q16: {m_rattle['melems_per_s']:7.2f} Melem/s ({m_rattle['ns_per_elem']:6.2f} ns) | GCC-O3 Q16: {m_c_q16['melems_per_s']:7.2f} Melem/s | GCC-O3 FP32 expf: {m_fp32['melems_per_s']:7.2f} Melem/s | Rattle/FP32={row['speedup_rattle_vs_fp32']:.2f}x | C-Q16/FP32={row['speedup_c_q16_vs_fp32']:.2f}x")

pathlib.Path('benchmark_results.json').write_text(json.dumps(results, indent=2))
