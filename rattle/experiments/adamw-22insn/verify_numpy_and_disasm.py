import ctypes, json, pathlib as P, re, statistics, time, numpy as np

root = P.Path(__file__).resolve().parent.parent
build = root / "build"

def count_innermost_vec_loop(dis_path, fn_substr, lanes_per_iter):
    lines = P.Path(dis_path).read_text().splitlines()
    in_fn = False
    fn_lines = []
    for l in lines:
        if f"<{fn_substr}>:" in l:
            in_fn = True
            continue
        if in_fn:
            if l.strip() == "":
                break
            fn_lines.append(l)
    insns = []
    for l in fn_lines:
        m = re.match(r"\s*([0-9a-f]+):\s+(?:[0-9a-f]{2}\s+)+\s*(.+)$", l)
        if m:
            insns.append((int(m.group(1), 16), m.group(2).strip()))
    best = None
    for idx, (addr, txt) in enumerate(insns):
        m = re.match(r"(jne|jb|jl|jnz)\s+([0-9a-f]+)", txt)
        if m:
            target = int(m.group(2), 16)
            if target < addr:
                start_idx = next((i for i, (a, _) in enumerate(insns) if a == target), None)
                if start_idx is not None:
                    body = insns[start_idx:idx+1]
                    if any("vsqrtps" in t or "sqrtps" in t for _, t in body):
                        if best is None or len(body) < len(best):
                            best = body
    assert best is not None, f"No vector hot loop found in {dis_path}::{fn_substr}"
    spills = sum(1 for _, t in best if "rsp" in t)
    mem_ops = sum(1 for _, t in best if "PTR [" in t and "rsp" not in t)
    vec_arith = sum(1 for _, t in best if re.match(r"v?(mul|add|sub|div|sqrt)ps\b", t))
    vec_regs = sorted(set(re.findall(r"\b[xyz]mm\d+\b", "\n".join(t for _, t in best))))
    stack_frame = any("sub    rsp" in t for _, t in insns)
    return {
        "static_insns_per_iter": len(best),
        "lanes_per_iter": lanes_per_iter,
        "insns_per_8_f32": round(len(best) * 8.0 / lanes_per_iter, 4),
        "stack_spills_in_loop": spills,
        "nonstack_mem_ops_per_iter": mem_ops,
        "nonstack_mem_ops_per_8_f32": round(mem_ops * 8.0 / lanes_per_iter, 4),
        "vec_arith_per_iter": vec_arith,
        "vec_regs_used": vec_regs,
        "vec_reg_count": len(vec_regs),
        "has_stack_frame": stack_frame,
        "loop_entry_addr": hex(best[0][0]),
        "loop_entry_mod16": best[0][0] % 16,
    }

static_audit = {
    "old_rattle_ordered": count_innermost_vec_loop("/var/tmp/dot-rattle-adamw-register.g6X3zy/ordered.dis", "ordered::rattle_adamw_fused", 8),
    "c_exact_avx2":       count_innermost_vec_loop(build / "c_avx2.dis", "adamw_c_exact", 8),
    "c_exact_native":     count_innermost_vec_loop(build / "c_native.dis", "adamw_c_exact", 8),
    "c_exact_avx512":     count_innermost_vec_loop(build / "c_avx512.dis", "adamw_c_exact", 16),
    "c_exact_ivybridge":  count_innermost_vec_loop(build / "c_ivybridge_avx1.dis", "adamw_c_exact", 8),
    "c_exact_sse2":       count_innermost_vec_loop(build / "c_sse2.dis", "adamw_c_exact", 4),
    "rattle_exact_x2":    count_innermost_vec_loop(build / "adamw_opt.dis", "adamw_opt::adamw_bulk_exact_x2", 16),
    "rattle_exact_x4":    count_innermost_vec_loop(build / "adamw_opt.dis", "adamw_opt::adamw_bulk_exact_x4", 32),
    "c_hoisted_avx2":     count_innermost_vec_loop(build / "c_avx2.dis", "adamw_c_hoisted", 8),
    "rattle_hoisted_x2":  count_innermost_vec_loop(build / "adamw_opt.dis", "adamw_opt::adamw_bulk_hoisted_x2", 16),
    "rattle_hoisted_x4":  count_innermost_vec_loop(build / "adamw_opt.dis", "adamw_opt::adamw_bulk_hoisted_x4", 32),
}

ivy_txt = (build / "c_ivybridge_avx1.dis").read_text()
sse2_txt = (build / "c_sse2.dis").read_text()
isa_opcode_audit = {
    "ivybridge_forbidden_avx2_hits": re.findall(r"\b(vpbroadcast|vinserti128|vextracti128|vfmadd|vfnmadd|vfmsub|vperm[dq]|zmm\d+)\b", ivy_txt),
    "sse2_forbidden_avx_hits": re.findall(r"\b(vmov|vmul|vadd|vsub|vdiv|vsqrt|vbroadcast|ymm\d+|zmm\d+|vzeroupper)\b", sse2_txt),
}
assert len(isa_opcode_audit["ivybridge_forbidden_avx2_hits"]) == 0
assert len(isa_opcode_audit["sse2_forbidden_avx_hits"]) == 0

# NumPy FP32 exact parity (8 consecutive steps) + NumPy wall-clock baseline at n=1,048,576
lib = ctypes.CDLL(str(build / "adamw_opt.so"))
def bind(sym):
    f = getattr(lib, sym)
    f.argtypes = [ctypes.c_void_p]*4 + [ctypes.c_uint64] + [ctypes.c_float]*7
    f.restype = ctypes.c_uint64
    return f

fn_x2 = bind("rattle_adamw_exact_x2")
fn_x4 = bind("rattle_adamw_exact_x4")

lr, decay, b1, b2, eps = np.float32(1e-3), np.float32(0.01), np.float32(0.9), np.float32(0.999), np.float32(1e-8)
one = np.float32(1.0)

def numpy_adamw_step(p, g, m, v, c1, c2):
    w = one - lr * decay
    mm = b1 * m + (one - b1) * g
    vv = b2 * v + (one - b2) * (g * g)
    denom = np.sqrt(vv / c2) + eps
    p[:] = p * w - lr * (mm / c1) / denom
    m[:] = mm
    v[:] = vv

numpy_parity = {}
for n in [1, 17, 33, 4096, 1048576]:
    rng = np.random.default_rng(20261224 + n)
    p0 = rng.standard_normal(n).astype(np.float32)
    g0 = rng.standard_normal(n).astype(np.float32)
    m0 = rng.standard_normal(n).astype(np.float32) * np.float32(0.1)
    v0 = np.abs(rng.standard_normal(n).astype(np.float32)) * np.float32(0.1) + np.float32(1e-6)
    pn, mn, vn = p0.copy(), m0.copy(), v0.copy()
    p2, m2, v2 = p0.copy(), m0.copy(), v0.copy()
    p4, m4, v4 = p0.copy(), m0.copy(), v0.copy()
    for s in range(1, 9):
        c1 = np.float32(1.0 - float(b1)**s)
        c2 = np.float32(1.0 - float(b2)**s)
        numpy_adamw_step(pn, g0, mn, vn, c1, c2)
        assert fn_x2(p2.ctypes.data, g0.ctypes.data, m2.ctypes.data, v2.ctypes.data, n, lr, decay, b1, b2, c1, c2, eps) == n
        assert fn_x4(p4.ctypes.data, g0.ctypes.data, m4.ctypes.data, v4.ctypes.data, n, lr, decay, b1, b2, c1, c2, eps) == n
    assert np.array_equal(pn.view(np.uint32), p2.view(np.uint32))
    assert np.array_equal(mn.view(np.uint32), m2.view(np.uint32))
    assert np.array_equal(vn.view(np.uint32), v2.view(np.uint32))
    assert np.array_equal(pn.view(np.uint32), p4.view(np.uint32))
    assert np.array_equal(mn.view(np.uint32), m4.view(np.uint32))
    assert np.array_equal(vn.view(np.uint32), v4.view(np.uint32))
    numpy_parity[str(n)] = {"steps": 8, "bit_exact_p_m_v": True}

# Measure NumPy wall-clock at n=1,048,576 (11 rounds)
n = 1048576
rng = np.random.default_rng(42)
p = rng.standard_normal(n).astype(np.float32)
g = rng.standard_normal(n).astype(np.float32)
m = rng.standard_normal(n).astype(np.float32) * np.float32(0.1)
v = np.abs(rng.standard_normal(n).astype(np.float32)) * np.float32(0.1) + np.float32(1e-6)
c1, c2 = np.float32(0.1), np.float32(0.001)
numpy_adamw_step(p, g, m, v, c1, c2)
np_times = []
for _ in range(11):
    t0 = time.perf_counter_ns()
    numpy_adamw_step(p, g, m, v, c1, c2)
    t1 = time.perf_counter_ns()
    np_times.append(t1 - t0)

out = {
    "static_disasm_audit": static_audit,
    "isa_opcode_audit": isa_opcode_audit,
    "numpy_8step_parity": numpy_parity,
    "numpy_n1M_wall_ns": {"median_ns": int(statistics.median(np_times)), "min_ns": int(min(np_times))},
}
(root / "STATIC_AND_NUMPY.json").write_text(json.dumps(out, indent=2))
print("STATIC_AND_NUMPY_OK")
