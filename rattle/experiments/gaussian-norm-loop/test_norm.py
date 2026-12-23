import array, hashlib, json, math, pathlib, random, struct, subprocess, sys

assert sys.byteorder == 'little'
table_bytes = pathlib.Path('exp-q16-table.u32le').read_bytes()
assert hashlib.sha256(table_bytes).hexdigest() == '80454d9704a7f53747d3e255d4dfd0883ccf9039d1572ed2eecbd059294f9f6d'
TABLE = struct.unpack('<3073I', table_bytes)

def exp_ref(x: int) -> int:
    if x >= 786432:
        return 0
    i, t = divmod(x, 256)
    return (TABLE[i] * (256 - t) + TABLE[i + 1] * t) // 256

def norm_row_ref(dists):
    d_min = min(dists)
    raw_w = [exp_ref(d - d_min) for d in dists]
    z = sum(raw_w)
    assert 65536 <= z <= len(dists) * 65536
    qs = [(w * 65536) // z for w in raw_w]
    rems = [(w * 65536) % z for w in raw_w]
    deficit = sum(rems) // z
    assert deficit == 65536 - sum(qs) and deficit < len(dists)
    return qs, deficit

# 1. Mode 1 comprehensive verification: all widths 1..192 + edge cases (tied minima, all-zero, huge u64 offsets, tail saturation)
rng = random.Random(20261223)
rows = [
    [0],
    [10**18],
    [0, 0],
    [500, 500, 500, 500],
    [0, 786431, 786432, 2**64 - 1],
    [10**15, 10**15 + 1, 10**15 + 786432, 10**15 + 10**9],
    [0] * 192,
    [0] + [1000000] * 191,
    [i * 4096 for i in range(192)],
]
for n in range(1, 193):
    base = rng.randrange(0, 10**12)
    r = [base + rng.randrange(0, 20 * 65536) for _ in range(n)]
    rows.append(r)
for _ in range(2048):
    n = rng.randint(1, 192)
    base = rng.randrange(0, 10**9)
    r = [base + rng.randrange(0, 16 * 65536) for _ in range(n)]
    rows.append(r)

buf = bytearray(table_bytes)
buf += struct.pack('<II', 1, len(rows))
for r in rows:
    buf += struct.pack('<I', len(r))
    buf += array.array('Q', r).tobytes()

p = subprocess.run(['./worker_norm'], input=bytes(buf), capture_output=True, timeout=30)
assert p.returncode == 0, f"Mode 1 failed: rc={p.returncode}, stderr={p.stderr[:200]}"
out = array.array('I')
out.frombytes(p.stdout)

pos = 0
max_deficit = 0
max_l1_fp64 = 0.0
max_w_err_fp64 = 0.0
total_elems = 0
for idx, r in enumerate(rows):
    n = len(r)
    got_q = list(out[pos:pos + n])
    got_def = out[pos + n]
    pos += n + 1
    ref_q, ref_def = norm_row_ref(r)
    assert got_q == ref_q, f"row {idx} weight mismatch"
    assert got_def == ref_def, f"row {idx} deficit mismatch"
    assert got_def < n and got_def <= 191
    assert sum(got_q) + got_def == 65536
    max_deficit = max(max_deficit, got_def)
    total_elems += n

    # Compare against exact FP64 softmax(-d/65536)
    d_min = min(r)
    ex = [math.exp(-(d - d_min) / 65536.0) if (d - d_min) < 200 * 65536 else 0.0 for d in r]
    tot = sum(ex)
    fp64_p = [e / tot for e in ex]
    l1 = sum(abs(q / 65536.0 - pf) for q, pf in zip(got_q, fp64_p))
    w_err = max(abs(q / 65536.0 - pf) for q, pf in zip(got_q, fp64_p))
    max_l1_fp64 = max(max_l1_fp64, l1)
    max_w_err_fp64 = max(max_w_err_fp64, w_err)
assert pos == len(out)

# 2. Mode 2 full Gaussian kernel regression (weighted value mixing across D=64 dims)
val_dim = 64
m2_rows = []
for i in range(256):
    n = 1 + (i % 192)
    base = rng.randrange(0, 10**6)
    dists = [base + rng.randrange(0, 12 * 65536) for _ in range(n)]
    vals = [rng.randint(0, 131072) for _ in range(n * val_dim)]
    m2_rows.append((dists, vals))

buf2 = bytearray(table_bytes)
buf2 += struct.pack('<III', 2, len(m2_rows), val_dim)
for dists, vals in m2_rows:
    buf2 += struct.pack('<I', len(dists))
    buf2 += array.array('Q', dists).tobytes()
    buf2 += array.array('I', vals).tobytes()

p2 = subprocess.run(['./worker_norm'], input=bytes(buf2), capture_output=True, timeout=30)
assert p2.returncode == 0, f"Mode 2 failed: rc={p2.returncode}"
out2 = array.array('I')
out2.frombytes(p2.stdout)
assert len(out2) == len(m2_rows) * (val_dim + 1)

max_val_err_fp64 = 0.0
m2_exact = 0
for r_idx, (dists, vals) in enumerate(m2_rows):
    n = len(dists)
    ref_q, ref_def = norm_row_ref(dists)
    base_o = r_idx * (val_dim + 1)
    got_vals = list(out2[base_o:base_o + val_dim])
    got_def = out2[base_o + val_dim]
    assert got_def == ref_def

    d_min = min(dists)
    ex = [math.exp(-(d - d_min) / 65536.0) for d in dists]
    tot = sum(ex)
    fp64_p = [e / tot for e in ex]

    for j in range(val_dim):
        ref_v = sum(ref_q[i] * vals[i * val_dim + j] for i in range(n)) // 65536
        assert got_vals[j] == ref_v, f"mode2 row {r_idx} dim {j}: {got_vals[j]} != {ref_v}"
        assert got_vals[j] <= 131072
        m2_exact += 1
        fp64_v = sum(fp64_p[i] * vals[i * val_dim + j] for i in range(n))
        # Normalized to [0, 1] scale (divide by 131072)
        max_val_err_fp64 = max(max_val_err_fp64, abs(got_vals[j] - fp64_v) / 131072.0)

# 3. Negative malformed-input tests (ALL must return exit code 2 and empty stdout)
bad_inputs = [
    b"short",
    bytes([table_bytes[0] ^ 1]) + table_bytes[1:] + struct.pack('<IIIQ', 1, 1, 1, 0),  # corrupted table
    table_bytes + struct.pack('<II', 99, 1),                                            # invalid mode
    table_bytes + struct.pack('<II', 1, 0),                                             # zero rows
    table_bytes + struct.pack('<III', 1, 1, 0),                                         # width 0
    table_bytes + struct.pack('<III', 1, 1, 193) + b'\x00' * (193 * 8),                # width 193 > 192
    table_bytes + struct.pack('<IIIQ', 1, 1, 1, 0) + b'\x00',                           # trailing garbage
    table_bytes + struct.pack('<IIIIQI', 2, 1, 1, 1, 0, 131073),                        # value > 131072
]
neg_rejected = 0
for b_in in bad_inputs:
    pr = subprocess.run(['./worker_norm'], input=b_in, capture_output=True, timeout=5)
    assert pr.returncode == 2 and not pr.stdout, f"negative test not rejected: rc={pr.returncode}"
    neg_rejected += 1

report = {
    "mode1_rows": len(rows),
    "mode1_total_weights": total_elems,
    "mode1_exact_match": True,
    "mode1_max_deficit_q16": max_deficit,
    "mode1_max_deficit_pct": round(100.0 * max_deficit / 65536.0, 6),
    "mode1_max_l1_vs_fp64": max_l1_fp64,
    "mode1_max_single_weight_err_vs_fp64": max_w_err_fp64,
    "mode2_rows": len(m2_rows),
    "mode2_val_dim": val_dim,
    "mode2_output_scalars_exact": m2_exact,
    "mode2_max_rel_val_err_vs_fp64": max_val_err_fp64,
    "negative_inputs_rejected": neg_rejected,
    "worker_norm_sha256": hashlib.sha256(pathlib.Path('worker_norm').read_bytes()).hexdigest(),
}
pathlib.Path('verify_results.json').write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
