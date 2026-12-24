import ctypes as C, json, math, re, statistics, time
from pathlib import Path
import numpy as np

ROOT = Path('/var/tmp/agy-rattle-adamw-3seed-fix-20261224')
rlib = C.CDLL(str(ROOT / 'librattle_adamw_suite.so'))
cavx = C.CDLL(str(ROOT / 'libc_adamw_avx2.so'))
cnat = C.CDLL(str(ROOT / 'libc_adamw_native.so'))

for fn in (rlib.rattle_adamw_exact, cavx.adamw_c_exact, cnat.adamw_c_exact):
    fn.argtypes = [C.POINTER(C.c_float)] * 4 + [C.c_uint64] + [C.c_float] * 7
    fn.restype = C.c_uint64
for fn in (rlib.rattle_adamw_hoisted, cavx.adamw_c_hoisted, cnat.adamw_c_hoisted):
    fn.argtypes = [C.POINTER(C.c_float)] * 4 + [C.c_uint64] + [C.c_float] * 8
    fn.restype = C.c_uint64

def ap(z): return z.ctypes.data_as(C.POINTER(C.c_float))

def inspect_hot_loop(dis_path, sym_substr):
    text = Path(dis_path).read_text()
    blocks = text.split('\n\n')
    fn_block = None
    for b in blocks:
        first = b.splitlines()[0] if b.splitlines() else ''
        if sym_substr in first and first.endswith(':'):
            fn_block = b
            break
    assert fn_block is not None, f"missing {sym_substr} in {dis_path}"
    insns = []
    for line in fn_block.splitlines()[1:]:
        m = re.match(r'\s*([0-9a-f]+):\s+(?:[0-9a-f]{2}\s+)+\s*(.+)$', line)
        if m:
            insns.append((int(m.group(1), 16), m.group(2).strip()))
    # Find the vector loop containing vsqrtps
    idx_map = {addr: i for i, (addr, _) in enumerate(insns)}
    loops = []
    for i, (addr, txt) in enumerate(insns):
        jm = re.match(r'j[a-z]+\s+([0-9a-f]+)\b', txt)
        if jm:
            tgt = int(jm.group(1), 16)
            if tgt in idx_map and idx_map[tgt] < i:
                body = insns[idx_map[tgt]:i+1]
                if any('vsqrtps' in t for _, t in body):
                    loops.append(body)
    assert loops, f"no vsqrtps vector loop found in {sym_substr}"
    # Pick the main vector loop (prefer ymm, largest width)
    body = max(loops, key=lambda b: (any('ymm' in t for _, t in b), -len(b)))
    vec_ops = {}
    spills = 0
    for _, t in body:
        op = t.split()[0]
        if op.startswith('v') and ('ps' in op or 'ss' in op):
            vec_ops[op] = vec_ops.get(op, 0) + 1
        if '[rsp' in t or '[rbp' in t:
            spills += 1
    return {
        'static_instructions': len(body),
        'vdivps': vec_ops.get('vdivps', 0),
        'vsqrtps': vec_ops.get('vsqrtps', 0),
        'stack_spills': spills,
        'vec_ops': vec_ops,
        'loop_lines': [f"{a:x}: {t}" for a, t in body],
    }

dis_summary = {
    'rattle_exact': inspect_hot_loop(ROOT / 'rattle_suite.dis', 'kernels::rattle_adamw_exact>'),
    'rattle_hoisted': inspect_hot_loop(ROOT / 'rattle_suite.dis', 'kernels::rattle_adamw_hoisted>'),
    'c_avx2_exact': inspect_hot_loop(ROOT / 'c_avx2.dis', '<adamw_c_exact>'),
    'c_avx2_hoisted': inspect_hot_loop(ROOT / 'c_avx2.dis', '<adamw_c_hoisted>'),
    'c_native_exact': inspect_hot_loop(ROOT / 'c_native.dis', '<adamw_c_exact>'),
    'c_native_hoisted': inspect_hot_loop(ROOT / 'c_native.dis', '<adamw_c_hoisted>'),
}

# Parity & speed test on N = 1,048,576 (8 steps for parity, 21 interleaved timing trials)
N = 1048576
rng = np.random.default_rng(20261224)
p0 = rng.normal(0, 0.1, N).astype(np.float32)
gs = [rng.normal(0, 0.05, N).astype(np.float32) for _ in range(8)]
lr, decay, b1, b2, eps = np.float32(0.0025), np.float32(0.10), np.float32(0.9), np.float32(0.999), np.float32(1e-8)

def run_8steps(kind, g_scale=1.0):
    p = p0.copy(); m = np.zeros(N, np.float32); v = np.zeros(N, np.float32)
    for t, g in enumerate(gs, 1):
        c1 = np.float32(1.0 - 0.9 ** t)
        c2 = np.float32(1.0 - 0.999 ** t)
        gs_f = np.float32(g_scale)
        if kind == 'numpy':
            gk = g * gs_f if g_scale != 1.0 else g
            m[:] = b1 * m + (np.float32(1.0) - b1) * gk
            v[:] = b2 * v + (np.float32(1.0) - b2) * (gk * gk)
            p[:] = p * (np.float32(1.0) - lr * decay) - lr * (m / c1) / (np.sqrt(v / c2) + eps)
        elif kind == 'rattle_exact':
            assert rlib.rattle_adamw_exact(ap(p), ap(g), ap(m), ap(v), N, float(lr), float(decay), float(b1), float(b2), float(c1), float(c2), float(eps)) == N
        elif kind == 'c_avx2_exact':
            assert cavx.adamw_c_exact(ap(p), ap(g), ap(m), ap(v), N, float(lr), float(decay), float(b1), float(b2), float(c1), float(c2), float(eps)) == N
        elif kind == 'rattle_hoisted':
            assert rlib.rattle_adamw_hoisted(ap(p), ap(g), ap(m), ap(v), N, float(lr), float(decay), float(b1), float(b2), float(c1), float(c2), float(eps), float(gs_f)) == N
        elif kind == 'c_avx2_hoisted':
            assert cavx.adamw_c_hoisted(ap(p), ap(g), ap(m), ap(v), N, float(lr), float(decay), float(b1), float(b2), float(c1), float(c2), float(eps), float(gs_f)) == N
    return p, m, v

ref_np = run_8steps('numpy', 1.0)
ref_re = run_8steps('rattle_exact', 1.0)
ref_ce = run_8steps('c_avx2_exact', 1.0)
ref_rh = run_8steps('rattle_hoisted', 1.0)
ref_ch = run_8steps('c_avx2_hoisted', 1.0)
ref_np_clip = run_8steps('numpy', 0.5)
ref_rh_clip = run_8steps('rattle_hoisted', 0.5)

def cmp(a, b):
    return {
        'p_bit_exact': int(np.array_equal(a[0], b[0])),
        'm_bit_exact': int(np.array_equal(a[1], b[1])),
        'v_bit_exact': int(np.array_equal(a[2], b[2])),
        'p_max_abs': float(np.max(np.abs(a[0] - b[0]))),
        'm_max_abs': float(np.max(np.abs(a[1] - b[1]))),
        'v_max_abs': float(np.max(np.abs(a[2] - b[2]))),
    }

parity = {
    'rattle_exact_vs_numpy': cmp(ref_re, ref_np),
    'rattle_exact_vs_c_avx2_exact': cmp(ref_re, ref_ce),
    'rattle_hoisted_vs_c_avx2_hoisted': cmp(ref_rh, ref_ch),
    'rattle_hoisted_vs_numpy': cmp(ref_rh, ref_np),
    'rattle_hoisted_clip05_vs_numpy': cmp(ref_rh_clip, ref_np_clip),
}

# Timing: 21 interleaved trials
names = ['rattle_exact', 'rattle_hoisted', 'c_avx2_exact', 'c_avx2_hoisted', 'c_native_exact', 'c_native_hoisted', 'numpy']
times = {k: [] for k in names}
p_buf = p0.copy(); g_buf = gs[0].copy(); m_buf = np.zeros(N, np.float32); v_buf = np.zeros(N, np.float32)
c1, c2 = np.float32(1.0 - 0.9**10), np.float32(1.0 - 0.999**10)
# Warmup
for _ in range(3):
    rlib.rattle_adamw_hoisted(ap(p_buf), ap(g_buf), ap(m_buf), ap(v_buf), N, float(lr), float(decay), float(b1), float(b2), float(c1), float(c2), float(eps), 1.0)
for trial in range(21):
    order = names[trial % len(names):] + names[:trial % len(names)]
    for k in order:
        p_buf[:] = p0; m_buf.fill(0); v_buf.fill(0)
        t0 = time.perf_counter_ns()
        if k == 'numpy':
            m_buf[:] = b1 * m_buf + (np.float32(1.0) - b1) * g_buf
            v_buf[:] = b2 * v_buf + (np.float32(1.0) - b2) * (g_buf * g_buf)
            p_buf[:] = p_buf * (np.float32(1.0) - lr * decay) - lr * (m_buf / c1) / (np.sqrt(v_buf / c2) + eps)
        elif k == 'rattle_exact':
            rlib.rattle_adamw_exact(ap(p_buf), ap(g_buf), ap(m_buf), ap(v_buf), N, float(lr), float(decay), float(b1), float(b2), float(c1), float(c2), float(eps))
        elif k == 'rattle_hoisted':
            rlib.rattle_adamw_hoisted(ap(p_buf), ap(g_buf), ap(m_buf), ap(v_buf), N, float(lr), float(decay), float(b1), float(b2), float(c1), float(c2), float(eps), 1.0)
        elif k == 'c_avx2_exact':
            cavx.adamw_c_exact(ap(p_buf), ap(g_buf), ap(m_buf), ap(v_buf), N, float(lr), float(decay), float(b1), float(b2), float(c1), float(c2), float(eps))
        elif k == 'c_avx2_hoisted':
            cavx.adamw_c_hoisted(ap(p_buf), ap(g_buf), ap(m_buf), ap(v_buf), N, float(lr), float(decay), float(b1), float(b2), float(c1), float(c2), float(eps), 1.0)
        elif k == 'c_native_exact':
            cnat.adamw_c_exact(ap(p_buf), ap(g_buf), ap(m_buf), ap(v_buf), N, float(lr), float(decay), float(b1), float(b2), float(c1), float(c2), float(eps))
        elif k == 'c_native_hoisted':
            cnat.adamw_c_hoisted(ap(p_buf), ap(g_buf), ap(m_buf), ap(v_buf), N, float(lr), float(decay), float(b1), float(b2), float(c1), float(c2), float(eps), 1.0)
        times[k].append(time.perf_counter_ns() - t0)

medians_ms = {k: round(statistics.median(v) / 1e6, 4) for k, v in times.items()}
out = {
    'n_params': N,
    'disassembly': {k: {kk: vv for kk, vv in d.items() if kk != 'loop_lines'} for k, d in dis_summary.items()},
    'rattle_hoisted_loop': dis_summary['rattle_hoisted']['loop_lines'],
    'parity_8steps': parity,
    'median_ms': medians_ms,
}
(ROOT / 'kernel_bench.json').write_text(json.dumps(out, indent=2) + '\n')
print(json.dumps({
    'disassembly': {k: {kk: vv for kk, vv in d.items() if kk != 'loop_lines' and kk != 'vec_ops'} for k, d in dis_summary.items()},
    'parity_8steps': parity,
    'median_ms': medians_ms,
}, indent=2))
