#!/usr/bin/env python3
"""
Step 4: Live GTX 1660 SUPER (sm_75) verification of:
  1. All 12 zero-ptxas direct-SASS 2,984-byte .cubin kernels emitted IN MEMORY
     by zero-`--unproved` `rattle_gpu_fp_graph_proved.so` (modes 0..11)
  2. Proved Floating-Point GPU Computation Graph Verifier (`rattle_verify_gpu_fp_graph`):
     - 8/8 malformed FP GPU graphs rejected (cycle, bad op, NaN, b<=0 SFU, a>b clamp,
       bad AdamW EMA, un-detached Pass2->Pass1 backprop leak)
     - 12-node end-to-end 2-pass detached + stability + AdamW FP GPU graph verified (`rc==0`)
       and executed node-by-node LIVE on physical Turing sm_75 silicon!
  3. Proved EDM schedule validator (`rattle_validate_edm_schedule`) &
     monotonic validation stop/rollback state machine (`rattle_val_rollback_step`).
"""
import ctypes, hashlib, json, math, pathlib, time
import numpy as np
import torch

WORK = pathlib.Path("/tmp/rattle_fp_graph_v2")
SO_PATH = WORK / "rattle_gpu_fp_graph_proved.so"
OUT_JSON = WORK / "gpu_12cubins_fp_graph_verify.json"

KERNEL_SPECS_12 = [
    (0,  "rgpu_axpby_f32",      "a*x + b*z"),
    (1,  "rgpu_mul_add_f32",    "a*(x*z + b)"),
    (2,  "rgpu_relu_axpby_f32", "max(0, a*x + b*z)"),
    (3,  "rgpu_sqdiff_f32",     "a*(x - z)^2 + b"),
    (4,  "rgpu_exp2_shift_f32", "exp2(a*(x - z) + b) [MUFU.EX2]"),
    (5,  "rgpu_log2_nll_f32",   "a*log2(x + b) + z [MUFU.LG2]"),
    (6,  "rgpu_euler_heun_f32", "x + a*(x - z) + b [EDM Euler/Heun]"),
    (7,  "rgpu_rcp_scale_f32",  "(a*x) / (z + b) [MUFU.RCP]"),
    (8,  "rgpu_add_clamp_f32",  "clamp(x + z, a, b) [FMNMX]"),
    (9,  "rgpu_rsqrt_norm_f32", "a*x*rsqrt(z + b) [MUFU.RSQ]"),
    (10, "rgpu_grad_clip_f32",  "x*min(1, a*rsqrt(z + b)) [MUFU.RSQ+FMNMX]"),
    (11, "rgpu_adamw_m2_f32",   "a*x + b*(z*z) [AdamW m2]"),
]


class ProvedGpuFpGraphDriver:
    def __init__(self, so_path: pathlib.Path):
        self.rlib = ctypes.CDLL(str(so_path))
        U8P = ctypes.POINTER(ctypes.c_uint8)
        U64P = ctypes.POINTER(ctypes.c_uint64)
        FP = ctypes.POINTER(ctypes.c_float)

        self.c_emit = self.rlib.rattle_emit_sm75_cubin_v2
        self.c_emit.argtypes = [ctypes.c_uint64, U8P]
        self.c_emit.restype = ctypes.c_uint64

        self.c_launch = self.rlib.rattle_gpu_launch_allowed
        self.c_launch.argtypes = [ctypes.c_uint64] * 6
        self.c_launch.restype = ctypes.c_int64

        self.c_verify_graph = self.rlib.rattle_verify_gpu_fp_graph
        self.c_verify_graph.argtypes = [U64P, U64P, U64P, U64P, FP, FP, U64P, U64P, ctypes.c_uint64, ctypes.c_uint64]
        self.c_verify_graph.restype = ctypes.c_int64

        self.c_sched = self.rlib.rattle_validate_edm_schedule
        self.c_sched.argtypes = [FP, ctypes.c_uint64, ctypes.c_float, FP]
        self.c_sched.restype = ctypes.c_int64

        self.c_rollback = self.rlib.rattle_val_rollback_step
        self.c_rollback.argtypes = [ctypes.c_float, ctypes.c_float, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_float, FP]
        self.c_rollback.restype = ctypes.c_int64

        self.c_mcmix = self.rlib.rattle_cpu_mc_mixture_nll_f32
        self.c_mcmix.argtypes = [FP, U64P, FP, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64]
        self.c_mcmix.restype = ctypes.c_int64

        self.c_mask = self.rlib.rattle_cpu_check_2t_mask
        self.c_mask.argtypes = [ctypes.c_uint64] * 3
        self.c_mask.restype = ctypes.c_int64

        self.libcuda = ctypes.CDLL("libcuda.so.1")
        assert self.libcuda.cuInit(0) == 0
        _ = torch.zeros(1, device="cuda")
        torch.cuda.synchronize()
        self.ctx = ctypes.c_void_p()
        assert self.libcuda.cuCtxGetCurrent(ctypes.byref(self.ctx)) == 0
        assert self.ctx.value is not None

        self.mods, self.funcs, self.shas = {}, {}, {}
        self.by_mode = {}
        self.launches = 0
        self.elements = 0

        buf = np.zeros(2984, dtype=np.uint8)
        for mode, name, _desc in KERNEL_SPECS_12:
            written = self.c_emit(mode, buf.ctypes.data_as(U8P))
            assert written == 2984, f"mode {mode} returned {written}"
            raw = buf.tobytes()
            self.shas[name] = hashlib.sha256(raw).hexdigest()
            mod = ctypes.c_void_p()
            rc = self.libcuda.cuModuleLoadData(ctypes.byref(mod), ctypes.c_char_p(raw))
            assert rc == 0, f"cuModuleLoadData failed for {name}: rc={rc}"
            fn = ctypes.c_void_p()
            rc = self.libcuda.cuModuleGetFunction(ctypes.byref(fn), mod, b"rgpu_tensor_f32")
            assert rc == 0, f"cuModuleGetFunction failed for {name}: rc={rc}"
            self.mods[name] = mod
            self.funcs[name] = fn
            self.by_mode[mode] = name
        assert self.c_emit(12, buf.ctypes.data_as(U8P)) == 0

    def _bind_ctx(self):
        cur = ctypes.c_void_p()
        self.libcuda.cuCtxGetCurrent(ctypes.byref(cur))
        if cur.value != self.ctx.value:
            assert self.libcuda.cuCtxSetCurrent(self.ctx) == 0

    def run_op(self, name: str, x: torch.Tensor, z: torch.Tensor, a: float, b: float, out: torch.Tensor = None, check_guard: bool = True) -> torch.Tensor:
        x_c = x.contiguous()
        z_c = z.contiguous()
        assert x_c.dtype == torch.float32 and z_c.dtype == torch.float32
        n = x_c.numel()
        assert z_c.numel() == n
        if out is None:
            out = torch.empty_like(x_c)
        if n == 0:
            return out
        self._bind_ctx()
        threads = 256
        blocks = (n + threads - 1) // threads
        if check_guard:
            ok = self.c_launch(blocks, threads, n, out.data_ptr(), x_c.data_ptr(), z_c.data_ptr())
            assert ok == 1, f"Launch guard rejected ({blocks}, {threads}, {n})"
        p_out = ctypes.c_uint64(out.data_ptr())
        p_x = ctypes.c_uint64(x_c.data_ptr())
        p_z = ctypes.c_uint64(z_c.data_ptr())
        p_a = ctypes.c_float(float(a))
        p_b = ctypes.c_float(float(b))
        p_n = ctypes.c_uint32(n)
        params = (ctypes.c_void_p * 6)(
            ctypes.addressof(p_out), ctypes.addressof(p_x), ctypes.addressof(p_z),
            ctypes.addressof(p_a), ctypes.addressof(p_b), ctypes.addressof(p_n),
        )
        stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        rc = self.libcuda.cuLaunchKernel(self.funcs[name], blocks, 1, 1, threads, 1, 1, 0, stream, params, None)
        assert rc == 0, f"cuLaunchKernel({name}) failed rc={rc}"
        self.launches += 1
        self.elements += n
        return out

    def verify_graph_nodes(self, nodes: list[dict], n_bufs: int) -> int:
        U64P = ctypes.POINTER(ctypes.c_uint64)
        FP = ctypes.POINTER(ctypes.c_float)
        ops = np.zeros(64, dtype=np.uint64)
        s0 = np.zeros(64, dtype=np.uint64)
        s1 = np.zeros(64, dtype=np.uint64)
        dst = np.zeros(64, dtype=np.uint64)
        av = np.zeros(64, dtype=np.float32)
        bv = np.zeros(64, dtype=np.float32)
        pid = np.zeros(64, dtype=np.uint64)
        sg = np.zeros(64, dtype=np.uint64)
        for i, nd in enumerate(nodes):
            ops[i] = nd["op"]
            s0[i] = nd["src0"]
            s1[i] = nd["src1"]
            dst[i] = nd["dst"]
            av[i] = np.float32(nd["a"])
            bv[i] = np.float32(nd["b"])
            pid[i] = nd["pass_id"]
            sg[i] = nd["stop_grad"]
        return int(self.c_verify_graph(
            ops.ctypes.data_as(U64P), s0.ctypes.data_as(U64P), s1.ctypes.data_as(U64P),
            dst.ctypes.data_as(U64P), av.ctypes.data_as(FP), bv.ctypes.data_as(FP),
            pid.ctypes.data_as(U64P), sg.ctypes.data_as(U64P), len(nodes), n_bufs
        ))


def ref_eval(mode: int, x: torch.Tensor, z: torch.Tensor, a: float, b: float) -> torch.Tensor:
    if mode == 0: return a * x + b * z
    if mode == 1: return a * (x * z + b)
    if mode == 2: return torch.clamp(a * x + b * z, min=0.0)
    if mode == 3: return a * (x - z) ** 2 + b
    if mode == 4: return torch.exp2(a * (x - z) + b)
    if mode == 5: return a * torch.log2(x + b) + z
    if mode == 6: return x + a * (x - z) + b
    if mode == 7: return (a * x) / (z + b)
    if mode == 8: return torch.clamp(x + z, min=a, max=b)
    if mode == 9: return a * x * torch.rsqrt(z + b)
    if mode == 10: return x * torch.clamp(a * torch.rsqrt(z + b), max=1.0)
    if mode == 11: return a * x + b * (z * z)
    raise ValueError(mode)


def main():
    drv = ProvedGpuFpGraphDriver(SO_PATH)
    dev = torch.device("cuda")
    torch.manual_seed(2026)

    report = {
        "gpu_name": torch.cuda.get_device_name(0),
        "so_sha256": hashlib.sha256(SO_PATH.read_bytes()).hexdigest(),
        "kernels_12": {},
        "fp_gpu_graph_negative_checks": {},
        "fp_gpu_graph_12node_live_exec": {},
        "edm_schedule_checks": {},
        "val_rollback_checks": {},
    }

    sizes = [1, 31, 33, 255, 257, 4097, 1048576]
    for mode, name, desc in KERNEL_SPECS_12:
        max_abs = 0.0
        oob_ok = True
        for n in sizes:
            if mode == 5:
                x = torch.empty(n, device=dev).uniform_(0.05, 50.0)
                z = torch.randn(n, device=dev)
                aa, bb = -1.0, 0.01
            elif mode in (7, 9, 10):
                x = torch.randn(n, device=dev)
                z = torch.empty(n, device=dev).uniform_(0.1, 25.0)
                aa, bb = (1.5, 0.01) if mode == 10 else (0.85, 0.05)
            elif mode == 4:
                x = torch.empty(n, device=dev).uniform_(-12.0, 0.0)
                z = torch.empty(n, device=dev).uniform_(0.0, 2.0)
                aa, bb = 1.44269504, 0.0
            elif mode == 8:
                x = torch.randn(n, device=dev) * 4.0
                z = torch.randn(n, device=dev) * 4.0
                aa, bb = -2.5, 2.5
            elif mode == 11:
                x = torch.empty(n, device=dev).uniform_(0.0, 2.0)
                z = torch.randn(n, device=dev)
                aa, bb = 0.99, 0.01
            else:
                x = torch.randn(n, device=dev)
                z = torch.randn(n, device=dev)
                aa, bb = 0.73125, -0.41875

            out_full = torch.full((n + 16,), -9999.5, device=dev)
            out_v = out_full[:n]
            drv.run_op(name, x, z, aa, bb, out=out_v)
            torch.cuda.synchronize()
            if not torch.all(out_full[n:] == -9999.5):
                oob_ok = False
            ref = ref_eval(mode, x, z, aa, bb)
            max_abs = max(max_abs, float((out_v - ref).abs().max().item()))

        # Bandwidth on 1M FP32 elements
        n_bw = 1048576
        xb = torch.empty(n_bw, device=dev).uniform_(0.5, 5.0)
        zb = torch.empty(n_bw, device=dev).uniform_(0.5, 5.0)
        ob = torch.empty(n_bw, device=dev)
        aa_b, bb_b = (-2.0, 2.0) if mode == 8 else ((0.99, 0.01) if mode == 11 else ((1.0, 0.01) if mode in (5, 7, 9, 10) else (0.73, -0.41)))
        for _ in range(10):
            drv.run_op(name, xb, zb, aa_b, bb_b, out=ob, check_guard=False)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(200):
            drv.run_op(name, xb, zb, aa_b, bb_b, out=ob, check_guard=False)
        torch.cuda.synchronize()
        gbs = (200 * n_bw * 12) / (time.perf_counter() - t0) / 1e9

        tol = 5e-6 if mode in (3, 4, 5, 7, 9, 10) else 2e-6
        assert oob_ok and max_abs <= tol, f"FAIL {name}: oob={oob_ok} max_abs={max_abs}"
        report["kernels_12"][name] = {
            "mode": mode, "formula": desc, "cubin_bytes": 2984,
            "cubin_sha256": drv.shas[name], "max_abs_err": max_abs,
            "oob_canary_ok": oob_ok, "bandwidth_gbs": round(gbs, 2),
        }
        print(f"[GPU OK mode={mode:2d}] {name:20s} abs={max_abs:.2e} oob={oob_ok} bw={gbs:6.1f} GB/s")

    # 2. Complete 12-node Proved 2-Pass Detached + Stability + AdamW FP GPU Computation Graph!
    # Leaf buffers 0..5: 0=x_clean, 1=noise, 2=var_buf(>0), 3=param_w, 4=adam_m1, 5=adam_m2(>=0)
    # Graph writes buffers 6..17 strictly topologically (n_bufs=18):
    valid_graph = [
        # Pass 1 (buffers 6..11)
        {"op": 0,  "src0": 0,  "src1": 1,  "dst": 6,  "a": 1.0,    "b": 0.5,    "pass_id": 1, "stop_grad": 0}, # EDM noisy mix
        {"op": 8,  "src0": 6,  "src1": 0,  "dst": 7,  "a": -6.0,   "b": 6.0,    "pass_id": 1, "stop_grad": 0}, # FMNMX activation clamp
        {"op": 9,  "src0": 7,  "src1": 2,  "dst": 8,  "a": 1.0,    "b": 1e-5,   "pass_id": 1, "stop_grad": 0}, # MUFU.RSQ RMS/cosine norm
        {"op": 4,  "src0": 8,  "src1": 2,  "dst": 9,  "a": 1.4427, "b": 0.0,    "pass_id": 1, "stop_grad": 0}, # MUFU.EX2 softmax exp
        {"op": 7,  "src0": 9,  "src1": 2,  "dst": 10, "a": 1.0,    "b": 1.0,    "pass_id": 1, "stop_grad": 0}, # MUFU.RCP prob scale
        {"op": 5,  "src0": 10, "src1": 0,  "dst": 11, "a": -1.0,   "b": 1e-6,   "pass_id": 1, "stop_grad": 0}, # MUFU.LG2 bpb NLL
        # Pass 2 (strictly DETACHED from Pass 1 via stop_grad=1 on Pass-1 input buf 8!)
        {"op": 6,  "src0": 8,  "src1": 0,  "dst": 12, "a": -0.5,   "b": 0.0,    "pass_id": 2, "stop_grad": 1}, # Euler/Heun refine (DETACHED!)
        {"op": 3,  "src0": 12, "src1": 0,  "dst": 13, "a": 0.5,    "b": 0.0,    "pass_id": 2, "stop_grad": 0}, # EDM sqdiff loss/grad
        {"op": 10, "src0": 13, "src1": 2,  "dst": 14, "a": 1.0,    "b": 1e-5,   "pass_id": 2, "stop_grad": 0}, # Fused L2 grad_clip
        {"op": 11, "src0": 5,  "src1": 14, "dst": 15, "a": 0.99,   "b": 0.01,   "pass_id": 2, "stop_grad": 0}, # AdamW m2 EMA
        {"op": 9,  "src0": 14, "src1": 15, "dst": 16, "a": -1e-3,  "b": 1e-6,   "pass_id": 2, "stop_grad": 0}, # AdamW step via MUFU.RSQ
        {"op": 8,  "src0": 3,  "src1": 16, "dst": 17, "a": -10.0,  "b": 10.0,   "pass_id": 2, "stop_grad": 0}, # Clamped param update
    ]
    assert drv.verify_graph_nodes(valid_graph, 18) == 0, "Valid 12-node FP GPU graph rejected!"

    # Execute verified 12-node FP GPU graph LIVE on GTX 1660 SUPER & verify parity vs PyTorch!
    N_g = 65536
    bufs_gpu = [None] * 18
    bufs_ref = [None] * 18
    bufs_gpu[0] = torch.randn(N_g, device=dev)
    bufs_gpu[1] = torch.randn(N_g, device=dev)
    bufs_gpu[2] = torch.empty(N_g, device=dev).uniform_(0.5, 4.0)
    bufs_gpu[3] = torch.randn(N_g, device=dev) * 0.2
    bufs_gpu[4] = torch.zeros(N_g, device=dev)
    bufs_gpu[5] = torch.empty(N_g, device=dev).uniform_(0.01, 0.5)
    for i in range(6):
        bufs_ref[i] = bufs_gpu[i].clone()
    max_node_abs = 0.0
    max_node_rel = 0.0
    for idx, nd in enumerate(valid_graph):
        op = nd["op"]
        bufs_gpu[nd["dst"]] = drv.run_op(drv.by_mode[op], bufs_gpu[nd["src0"]], bufs_gpu[nd["src1"]], nd["a"], nd["b"])
        bufs_ref[nd["dst"]] = ref_eval(op, bufs_ref[nd["src0"]], bufs_ref[nd["src1"]], nd["a"], nd["b"])
        torch.cuda.synchronize()
        assert torch.isfinite(bufs_gpu[nd["dst"]]).all(), f"Non-finite output at node {idx}!"
        diff = (bufs_gpu[nd["dst"]] - bufs_ref[nd["dst"]]).abs()
        err_a = float(diff.max().item())
        err_r = float((diff / bufs_ref[nd["dst"]].abs().clamp(min=1.0)).max().item())
        max_node_abs = max(max_node_abs, err_a)
        max_node_rel = max(max_node_rel, err_r)
    assert max_node_rel < 5e-6, f"12-node FP GPU graph rel err {max_node_rel} (abs={max_node_abs})"
    report["fp_gpu_graph_12node_live_exec"] = {
        "nodes": len(valid_graph), "elements_per_node": N_g, "all_finite": True,
        "max_node_abs_err": max_node_abs, "max_node_rel_err": max_node_rel, "verifier_rc": 0,
    }
    print(f"[FP GPU GRAPH LIVE OK] 12-node detached 2-pass+stability+AdamW graph verified & executed on GPU: max_rel={max_node_rel:.2e} max_abs={max_node_abs:.2e}, all_finite=True")

    # 8 malformed GPU FP graphs MUST fail closed with exact error codes!
    def mutate(idx, **kw):
        g = [dict(x) for x in valid_graph]
        g[idx].update(kw)
        return g

    neg_cases = [
        ("bad_opcode_12",         mutate(0, op=12),                 -2),
        ("cycle_self_loop",       mutate(0, src0=6),                -3),
        ("raw_backward_edge",     mutate(1, src0=9),                -3),
        ("nan_scalar_a",          mutate(0, a=float("nan")),        -4),
        ("rsqrt_zero_eps",        mutate(2, b=0.0),                 -5),
        ("grad_clip_neg_radius",  mutate(8, a=-0.5),                -5),
        ("clamp_inverted_bounds", mutate(1, a=5.0, b=-5.0),         -6),
        ("adamw_beta2_gt1",       mutate(9, a=1.05),                -7),
        ("undetached_pass2_leak", mutate(6, stop_grad=0),           -8),
    ]
    for cname, g_bad, exp_rc in neg_cases:
        got = drv.verify_graph_nodes(g_bad, 18)
        assert got == exp_rc, f"Graph guard {cname} returned {got}, expected {exp_rc}"
        report["fp_gpu_graph_negative_checks"][cname] = {"rc": got, "expected": exp_rc}
    print(f"[FP GPU GRAPH GUARDS OK] {len(neg_cases)}/{len(neg_cases)} malformed FP GPU graphs rejected fail-closed!")

    # 3. Proved EDM schedule validator + Validation stop/rollback state machine checks
    FP = ctypes.POINTER(ctypes.c_float)
    sig_ok = np.zeros(64, dtype=np.float32)
    sig_ok[:8] = np.geomspace(5.0, 0.05, 8).astype(np.float32)
    precond = np.zeros(256, dtype=np.float32)
    assert drv.c_sched(sig_ok.ctypes.data_as(FP), 8, 1.0, precond.ctypes.data_as(FP)) == 0
    # Check accuracy vs FP64
    max_s_err = 0.0
    for i in range(8):
        s = float(sig_ok[i])
        ref_v = [1.0 / math.sqrt(s*s + 1.0), 1.0 / (s*s + 1.0), s / math.sqrt(s*s + 1.0), (s*s) / (s*s + 1.0)]
        for j in range(4):
            max_s_err = max(max_s_err, abs(float(precond[i*4 + j]) - ref_v[j]))
    assert max_s_err < 2e-6
    sig_nonmono = sig_ok.copy(); sig_nonmono[3] = sig_nonmono[2]
    assert drv.c_sched(sig_nonmono.ctypes.data_as(FP), 8, 1.0, precond.ctypes.data_as(FP)) == -3
    sig_zero = sig_ok.copy(); sig_zero[7] = 0.0
    assert drv.c_sched(sig_zero.ctypes.data_as(FP), 8, 1.0, precond.ctypes.data_as(FP)) == -2
    report["edm_schedule_checks"] = {"valid_8step_max_err": max_s_err, "nonmono_rc": -3, "zero_sigma_rc": -2}

    st = np.zeros(4, dtype=np.float32)
    assert drv.c_rollback(3.5, 4.0, 0, 5, 0.15, st.ctypes.data_as(FP)) == 0 and abs(st[0] - 3.5) < 1e-6
    assert drv.c_rollback(3.55, 3.5, 1, 5, 0.15, st.ctypes.data_as(FP)) == 1 and abs(st[0] - 3.5) < 1e-6
    assert drv.c_rollback(3.80, 3.5, 1, 5, 0.15, st.ctypes.data_as(FP)) == 2 and abs(st[2] - 0.5) < 1e-6 and st[3] == 1.0
    assert drv.c_rollback(3.55, 3.5, 4, 5, 0.15, st.ctypes.data_as(FP)) == 3 and st[2] == 0.0 and st[3] == 1.0
    assert drv.c_rollback(float("nan"), 3.5, 0, 5, 0.15, st.ctypes.data_as(FP)) == -1 and abs(st[0] - 3.5) < 1e-6 and st[3] == 1.0
    report["val_rollback_checks"] = {"new_best": 0, "keep": 1, "drift_rollback": 2, "patience_stop": 3, "nan_instant_rollback": -1}
    print(f"[STABILITY LAYER OK] EDM schedule (err={max_s_err:.2e}) + 5/5 validation rollback transitions passed!")

    OUT_JSON.write_text(json.dumps(report, indent=2))
    print(f"ALL_12_CUBINS_AND_FP_GPU_GRAPH_VERIFIED_LIVE! (launches={drv.launches}, elems={drv.elements})")


if __name__ == "__main__":
    main()
