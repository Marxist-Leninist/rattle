#!/usr/bin/env python3
"""Part C: Full 3-Seed x 3-Repeat x 2-Track Isolated Qualification in Unmodified neural-quality.so (strict tol=0)."""
import ctypes as C
import hashlib
import json
import math
import pathlib
import platform
import struct
import subprocess
import sys
import time
import numpy as np

WORK = pathlib.Path("/mnt/geth-vol1/agy-rattle-1p4m-overfit-promotion-20261224")
PLANNER_DIR = pathlib.Path("/mnt/geth-vol1/agy-rattle-neural-quality-gpu-qual-20261224/upstream-planner")
DATA_DIR = pathlib.Path("/var/tmp/dyadic-source-repro.AtVAkn")
TRAIN_FILE = DATA_DIR / "train-6201.u8"
LOCKED_TEST_FILE = WORK / "locked_test.u8"
DSO_PATH = WORK / "librattle_stable_opt.so"
TRACE_BIN = WORK / "trace_stable"

sys.path.insert(0, str(PLANNER_DIR))
import quality_host as Q

SEQ_LEN = 64
BATCH_SIZE = 8
HORIZON_STEPS = 96
WARMUP_STEPS = 16
TOKEN_BUDGET = HORIZON_STEPS * BATCH_SIZE * SEQ_LEN  # 49,152 tokens
WALL_BUDGET_NS = 5_200_000_000  # 5.2s (+/-5% = +/-260ms, >> ~54ms step)
SEEDS = [9511, 9512, 9513]  # 3 locked test seeds (disjoint from dev seed 9510)
REPEATS = 3

MODEL_CFG = {
    "arch": "causal-transformer-3L-6H-d192",
    "vocab": 256,
    "seq_len": SEQ_LEN,
    "d": 192,
    "n_layers": 3,
    "n_heads": 6,
    "tied_embed": True,
}

CANDIDATES = {
    "baseline_const_lr12e-3_noclip": {
        "kind": "adamw", "trace_kind": "adamw_base", "g_scale_ref": 1.0,
        "lr_peak_u": 12000, "lr_floor_u": 12000, "warmup": 0, "wd": 0.01, "clip": 0.0,
    },
    "rattle_adamw_hoisted_clip_sched": {
        "kind": "adamw", "trace_kind": "adamw_clip", "g_scale_ref": 0.625,
        "lr_peak_u": 3000, "lr_floor_u": 300, "warmup": WARMUP_STEPS, "wd": 0.05, "clip": 1.0,
    },
    "rattle_lion_clip_sched": {
        "kind": "lion", "trace_kind": "lion_clip", "g_scale_ref": 0.625,
        "lr_peak_u": 1000, "lr_floor_u": 100, "warmup": WARMUP_STEPS, "wd": 0.10, "clip": 1.0,
    },
    "rattle_factored_clip_sched": {
        "kind": "factored", "trace_kind": "factored_clip", "g_scale_ref": 0.625,
        "lr_peak_u": 3000, "lr_floor_u": 300, "warmup": WARMUP_STEPS, "wd": 0.05, "clip": 1.0,
    },
}
ORDER = [
    "baseline_const_lr12e-3_noclip",
    "rattle_adamw_hoisted_clip_sched",
    "rattle_lion_clip_sched",
    "rattle_factored_clip_sched",
]


def canon(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def sqrt_f32_2nr_py(x: float) -> float:
    x = f32(x)
    xp = f32(x + f32(1.0e-30))
    hx = f32(f32(0.5) * xp)
    bits = struct.unpack("<I", struct.pack("<f", xp))[0]
    y_bits = (0x5f375a86 - (bits >> 1)) & 0xFFFFFFFF
    y = struct.unpack("<f", struct.pack("<I", y_bits))[0]
    y = f32(y * f32(f32(1.5) - f32(hx * f32(y * y))))
    y = f32(y * f32(f32(1.5) - f32(hx * f32(y * y))))
    return f32(x * y)


def vmhwm_bytes() -> int:
    for line in pathlib.Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmHWM:"):
            return int(line.split()[1]) * 1024
    raise RuntimeError("VmHWM not found")


def load_lib():
    lib = C.CDLL(str(DSO_PATH))
    lib.rattle_adamw_hoisted_clip_step.argtypes = [C.c_void_p]*4 + [C.c_uint64] + [C.c_float]*8
    lib.rattle_adamw_hoisted_clip_step.restype = C.c_uint64
    lib.rattle_lion_clip_step.argtypes = [C.c_void_p]*3 + [C.c_uint64] + [C.c_float]*5
    lib.rattle_lion_clip_step.restype = C.c_uint64
    lib.rattle_factored_2d_clip_step.argtypes = [C.c_void_p]*4 + [C.c_uint64]*2 + [C.c_float]*6
    lib.rattle_factored_2d_clip_step.restype = C.c_uint64
    lib.rattle_lr_schedule_bounded.argtypes = [C.c_uint64]*5
    lib.rattle_lr_schedule_bounded.restype = C.c_uint64
    return lib


def check_candidate_parity(lib, cid: str, cfg: dict, workload_hash: str, impl_sha: str, cfg_sha: str):
    rng = np.random.default_rng(20261224)
    R, COLS = 16, 16
    N = R * COLS
    w0 = rng.normal(0.0, 0.25, N).astype(np.float32)
    g0 = rng.normal(0.0, 0.50, N).astype(np.float32)
    m0 = rng.normal(0.0, 0.05, N).astype(np.float32)
    v0 = rng.uniform(0.001, 0.20, N).astype(np.float32)
    rv0 = rng.uniform(0.01, 0.20, R).astype(np.float32)
    cv0 = rng.uniform(0.01, 0.20, COLS).astype(np.float32)

    kind = cfg["kind"]
    gs = f32(cfg["g_scale_ref"])
    lr = f32(cfg["lr_peak_u"] * 1e-6)
    wd = f32(cfg["wd"])

    if kind == "adamw":
        wn, mn, vn = w0.copy(), m0.copy(), v0.copy()
        wr, mr, vr = w0.copy(), m0.copy(), v0.copy()
        b1, b2, eps = f32(0.9), f32(0.999), f32(1e-8)
        bc1, bc2 = f32(1.0 / (1.0 - 0.9)), f32(1.0 / math.sqrt(1.0 - 0.999))
        assert lib.rattle_adamw_hoisted_clip_step(
            wn.ctypes.data, g0.ctypes.data, mn.ctypes.data, vn.ctypes.data,
            N, lr, b1, b2, eps, wd, bc1, bc2, gs
        ) == N
        decay = f32(f32(1.0) - f32(lr * wd))
        om1 = f32(f32(f32(1.0) - b1) * gs)
        om2 = f32(f32(f32(1.0) - b2) * f32(gs * gs))
        step_sc = f32(f32(lr * bc1) / bc2)
        eps_sc = f32(eps / bc2)
        for i in range(N):
            gi = float(g0[i])
            mi = f32(f32(b1 * float(mr[i])) + f32(om1 * gi))
            vi = f32(f32(b2 * float(vr[i])) + f32(om2 * f32(gi * gi)))
            mr[i], vr[i] = mi, vi
            denom = f32(sqrt_f32_2nr_py(vi) + eps_sc)
            wr[i] = f32(f32(float(wr[i]) * decay) - f32(f32(step_sc * mi) / denom))
        nat_sha = sha_bytes(wn.tobytes() + mn.tobytes() + vn.tobytes())
        ref_sha = sha_bytes(wr.tobytes() + mr.tobytes() + vr.tobytes())
    elif kind == "lion":
        wn, mn = w0.copy(), m0.copy()
        wr, mr = w0.copy(), m0.copy()
        b1, b2 = f32(0.9), f32(0.99)
        assert lib.rattle_lion_clip_step(
            wn.ctypes.data, g0.ctypes.data, mn.ctypes.data, N, lr, b1, b2, wd, gs
        ) == N
        decay = f32(f32(1.0) - f32(lr * wd))
        om1 = f32(f32(f32(1.0) - b1) * gs)
        om2 = f32(f32(f32(1.0) - b2) * gs)
        for i in range(N):
            gi = float(g0[i])
            mi_old = float(mr[i])
            u = f32(f32(b1 * mi_old) + f32(om1 * gi))
            s = f32(1.0) if u > 0.0 else (f32(-1.0) if u < 0.0 else f32(0.0))
            wr[i] = f32(f32(float(wr[i]) * decay) - f32(lr * s))
            mr[i] = f32(f32(b2 * mi_old) + f32(om2 * gi))
        nat_sha = sha_bytes(wn.tobytes() + mn.tobytes())
        ref_sha = sha_bytes(wr.tobytes() + mr.tobytes())
    elif kind == "factored":
        wn, rvn, cvn = w0.copy(), rv0.copy(), cv0.copy()
        wr, rvr, cvr = w0.copy(), rv0.copy(), cv0.copy()
        b2, eps = f32(0.999), f32(1e-8)
        bc2 = f32(1.0 / math.sqrt(1.0 - 0.999))
        assert lib.rattle_factored_2d_clip_step(
            wn.ctypes.data, g0.ctypes.data, rvn.ctypes.data, cvn.ctypes.data,
            R, COLS, lr, b2, eps, wd, bc2, gs
        ) == N
        decay = f32(f32(1.0) - f32(lr * wd))
        o2 = f32(f32(1.0) - b2)
        eps_sq = f32(1.0e-30)
        inv_cols, inv_rows = f32(f32(1.0) / f32(COLS)), f32(f32(1.0) / f32(R))
        gs2 = f32(gs * gs)
        for c in range(COLS):
            cvr[c] = f32(b2 * float(cvr[c]))
        o2_inv_rows = f32(o2 * inv_rows)
        rv_sum = f32(0.0)
        for r in range(R):
            r_acc = f32(0.0)
            for c in range(COLS):
                gi = float(g0[r * COLS + c])
                g2 = f32(f32(gs2 * f32(gi * gi)) + eps_sq)
                r_acc = f32(r_acc + g2)
                cvr[c] = f32(float(cvr[c]) + f32(o2_inv_rows * g2))
            r_new = f32(f32(b2 * float(rvr[r])) + f32(o2 * f32(r_acc * inv_cols)))
            rvr[r] = r_new
            rv_sum = f32(rv_sum + r_new)
        rv_mean = f32(rv_sum * inv_rows)
        inv_rv_mean = f32(f32(1.0) / rv_mean) if rv_mean > f32(1.0e-30) else f32(1.0)
        step_sc_g = f32(f32(lr * gs) / bc2)
        eps_sc = f32(eps / bc2)
        for r in range(R):
            r_scale = f32(float(rvr[r]) * inv_rv_mean)
            for c in range(COLS):
                idx = r * COLS + c
                v_hat = f32(r_scale * float(cvr[c]))
                denom = f32(sqrt_f32_2nr_py(v_hat) + eps_sc)
                gi = float(g0[idx])
                wr[idx] = f32(f32(float(wr[idx]) * decay) - f32(f32(step_sc_g * gi) / denom))
        nat_sha = sha_bytes(wn.tobytes() + rvn.tobytes() + cvn.tobytes())
        ref_sha = sha_bytes(wr.tobytes() + rvr.tobytes() + cvr.tobytes())
    else:
        raise ValueError(kind)

    assert nat_sha == ref_sha, f"Exact parity mismatch for {cid}"
    parity_payload = {
        "id": cid,
        "workload_sha256": workload_hash,
        "implementation_sha256": impl_sha,
        "optimizer_config_sha256": cfg_sha,
        "kind": "exact",
        "reference_sha256": ref_sha,
        "native_sha256": nat_sha,
        "passed": True,
    }
    parity_bytes = canon(parity_payload)
    parity_field = {
        "kind": "exact",
        "reference_sha256": ref_sha,
        "native_sha256": nat_sha,
        "receipt_sha256": sha_bytes(parity_bytes),
        "passed": True,
    }
    return parity_field, parity_bytes


def measure_ptrace_instructions(cid: str, trace_kind: str, workload_hash: str, impl_sha: str, cfg_sha: str):
    counts = []
    out_hashes = []
    for _ in range(REPEATS):
        res = json.loads(subprocess.check_output([str(TRACE_BIN), str(DSO_PATH), trace_kind], text=True, timeout=30))
        counts.append(int(res["instructions"]))
        out_hashes.append(res["out_sha256"])
    assert len(set(out_hashes)) == 1, f"Non-deterministic traced output for {cid}"
    region_sha = sha_bytes(b"single_step_call_rattle_stable_opt_16x16_fp32")
    fixture_sha = sha_bytes(b"deterministic_16x16_fp32_fixture_v1")
    trace_payload = {
        "id": cid,
        "workload_sha256": workload_hash,
        "implementation_sha256": impl_sha,
        "optimizer_config_sha256": cfg_sha,
        "kind": "ptrace-user-space-dynamic",
        "region_sha256": region_sha,
        "fixture_sha256": fixture_sha,
        "elements": 256,
        "counts": counts,
        "exact_output_check": True,
    }
    trace_bytes = canon(trace_payload)
    trace_field = {
        "kind": "ptrace-user-space-dynamic",
        "region_sha256": region_sha,
        "fixture_sha256": fixture_sha,
        "elements": 256,
        "counts": counts,
        "exact_output_check": True,
        "receipt_sha256": sha_bytes(trace_bytes),
    }
    return trace_field, trace_bytes


def run_worker():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)

    mode = sys.argv[2]

    class TransformerBlock(nn.Module):
        def __init__(self, d, n_heads):
            super().__init__()
            self.ln1 = nn.LayerNorm(d)
            self.qkv = nn.Linear(d, 3 * d, bias=False)
            self.proj = nn.Linear(d, d, bias=False)
            self.ln2 = nn.LayerNorm(d)
            self.fc1 = nn.Linear(d, 4 * d)
            self.fc2 = nn.Linear(4 * d, d)
            self.n_heads = n_heads
            self.hd = d // n_heads

        def forward(self, x):
            B, T, C_ = x.shape
            q, k, v = self.qkv(self.ln1(x)).chunk(3, dim=-1)
            q = q.view(B, T, self.n_heads, self.hd).transpose(1, 2)
            k = k.view(B, T, self.n_heads, self.hd).transpose(1, 2)
            v = v.view(B, T, self.n_heads, self.hd).transpose(1, 2)
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            x = x + self.proj(y.transpose(1, 2).contiguous().view(B, T, C_))
            return x + self.fc2(F.gelu(self.fc1(self.ln2(x))))

    class LargeTransformerLM(nn.Module):
        def __init__(self):
            super().__init__()
            d = MODEL_CFG["d"]
            self.tok = nn.Embedding(256, d)
            self.pos = nn.Embedding(SEQ_LEN, d)
            nn.init.normal_(self.tok.weight, 0.0, 0.02)
            nn.init.normal_(self.pos.weight, 0.0, 0.02)
            self.blocks = nn.ModuleList([TransformerBlock(d, MODEL_CFG["n_heads"]) for _ in range(MODEL_CFG["n_layers"])])
            self.ln_f = nn.LayerNorm(d)
            self.head = nn.Linear(d, 256, bias=False)
            self.head.weight = self.tok.weight

        def forward(self, idx):
            x = self.tok(idx) + self.pos(torch.arange(idx.shape[1]))
            for b in self.blocks:
                x = b(x)
            return self.head(self.ln_f(x))

    def init_digest(model):
        h = hashlib.sha256()
        for name, p in model.named_parameters():
            h.update(name.encode("utf-8"))
            h.update(p.detach().contiguous().numpy().tobytes())
        return h.hexdigest()

    if mode == "init_hashes":
        out = {}
        n_params = 0
        for s in SEEDS:
            torch.manual_seed(s)
            m = LargeTransformerLM()
            n_params = sum(p.numel() for p in m.parameters())
            out[str(s)] = init_digest(m)
        print(json.dumps({"n_params": n_params, "seed_init_sha256": out}))
        return

    cid, track, seed = sys.argv[3], sys.argv[4], int(sys.argv[5])
    cfg = CANDIDATES[cid]
    lib = load_lib()

    tr_t = torch.tensor(list(TRAIN_FILE.read_bytes()), dtype=torch.long)
    te_t = torch.tensor(list(LOCKED_TEST_FILE.read_bytes()), dtype=torch.long)
    n_tr = (len(tr_t) - 1) // SEQ_LEN
    tr_x = torch.stack([tr_t[i * SEQ_LEN : i * SEQ_LEN + SEQ_LEN] for i in range(n_tr)])
    tr_y = torch.stack([tr_t[i * SEQ_LEN + 1 : i * SEQ_LEN + SEQ_LEN + 1] for i in range(n_tr)])
    n_te = (len(te_t) - 1) // SEQ_LEN
    te_x = torch.stack([te_t[i * SEQ_LEN : i * SEQ_LEN + SEQ_LEN] for i in range(n_te)])
    te_y = torch.stack([te_t[i * SEQ_LEN + 1 : i * SEQ_LEN + SEQ_LEN + 1] for i in range(n_te)])

    @torch.no_grad()
    def eval_bpb(model):
        model.eval()
        loss = F.cross_entropy(model(te_x).reshape(-1, 256), te_y.reshape(-1)).item()
        model.train()
        return loss / math.log(2.0)

    def make_state(params, kind):
        state = []
        payload = 0
        for p in params:
            if kind == "adamw":
                m = torch.zeros_like(p).contiguous()
                v = torch.zeros_like(p).contiguous()
                state.append(("adamw", m, v))
                payload += 2 * p.numel() * 4
            elif kind == "lion":
                m = torch.zeros_like(p).contiguous()
                state.append(("lion", m))
                payload += p.numel() * 4
            elif kind == "factored":
                if p.ndim == 2 and p.shape[0] >= 3 and p.shape[1] >= 3:
                    rv = torch.zeros(p.shape[0], dtype=torch.float32).contiguous()
                    cv = torch.zeros(p.shape[1], dtype=torch.float32).contiguous()
                    state.append(("factored", rv, cv))
                    payload += (p.shape[0] + p.shape[1]) * 4
                else:
                    m = torch.zeros_like(p).contiguous()
                    v = torch.zeros_like(p).contiguous()
                    state.append(("adamw", m, v))
                    payload += 2 * p.numel() * 4
        return state, payload

    def opt_step(params, state, step_num):
        if cfg["warmup"] > 0:
            s_clamped = min(step_num, HORIZON_STEPS)
            lr_u = lib.rattle_lr_schedule_bounded(s_clamped, cfg["warmup"], HORIZON_STEPS, cfg["lr_peak_u"], cfg["lr_floor_u"])
            lr = lr_u * 1e-6
        else:
            lr = cfg["lr_peak_u"] * 1e-6

        g_scale = 1.0
        if cfg["clip"] > 0.0:
            sq_sum = 0.0
            for p in params:
                if p.grad is not None:
                    sq_sum += float(torch.sum(p.grad * p.grad).item())
            gn = math.sqrt(sq_sum)
            if gn > cfg["clip"]:
                g_scale = cfg["clip"] / gn

        bc1_inv = 1.0 / (1.0 - 0.9 ** step_num)
        bc2_sqrt_inv = 1.0 / math.sqrt(1.0 - 0.999 ** step_num)

        for p, st in zip(params, state):
            g = p.grad.contiguous()
            kind = st[0]
            if kind == "adamw":
                assert lib.rattle_adamw_hoisted_clip_step(
                    p.data.data_ptr(), g.data_ptr(), st[1].data_ptr(), st[2].data_ptr(),
                    p.numel(), lr, 0.9, 0.999, 1e-8, cfg["wd"], bc1_inv, bc2_sqrt_inv, g_scale
                ) == p.numel()
            elif kind == "lion":
                assert lib.rattle_lion_clip_step(
                    p.data.data_ptr(), g.data_ptr(), st[1].data_ptr(),
                    p.numel(), lr, 0.9, 0.99, cfg["wd"], g_scale
                ) == p.numel()
            else:
                assert lib.rattle_factored_2d_clip_step(
                    p.data.data_ptr(), g.data_ptr(), st[1].data_ptr(), st[2].data_ptr(),
                    p.shape[0], p.shape[1], lr, 0.999, 1e-8, cfg["wd"], bc2_sqrt_inv, g_scale
                ) == p.numel()

    elapsed_list, peak_list, bpb_list, steps_list = [], [], [], []
    init_sha = None
    payload_bytes = 0

    for rep in range(REPEATS):
        torch.manual_seed(seed)
        model = LargeTransformerLM()
        if init_sha is None:
            init_sha = init_digest(model)
        params = [p for p in model.parameters() if p.requires_grad]
        state, payload_bytes = make_state(params, cfg["kind"])
        rng = torch.Generator().manual_seed(seed * 10000 + 7)
        step_num = 0
        t0 = time.perf_counter_ns()
        if track == "equal_tokens":
            for _ in range(HORIZON_STEPS):
                idx = torch.randint(0, n_tr, (BATCH_SIZE,), generator=rng)
                for p in params:
                    p.grad = None
                loss = F.cross_entropy(model(tr_x[idx]).reshape(-1, 256), tr_y[idx].reshape(-1))
                loss.backward()
                step_num += 1
                opt_step(params, state, step_num)
            elapsed_ns = time.perf_counter_ns() - t0
        else:
            last_dt = 0
            while True:
                now = time.perf_counter_ns() - t0
                if step_num > 0 and now + (last_dt // 2) >= WALL_BUDGET_NS:
                    break
                ts0 = time.perf_counter_ns()
                idx = torch.randint(0, n_tr, (BATCH_SIZE,), generator=rng)
                for p in params:
                    p.grad = None
                loss = F.cross_entropy(model(tr_x[idx]).reshape(-1, 256), tr_y[idx].reshape(-1))
                loss.backward()
                step_num += 1
                opt_step(params, state, step_num)
                last_dt = time.perf_counter_ns() - ts0
            elapsed_ns = time.perf_counter_ns() - t0

        bpb = eval_bpb(model)
        assert math.isfinite(bpb), f"Non-finite bpb on {cid}/{track}/{seed}"
        elapsed_list.append(int(elapsed_ns))
        peak_list.append(int(vmhwm_bytes()))
        bpb_list.append(f"{bpb:.6f}")
        steps_list.append(step_num)
        del model, params, state

    print(json.dumps({
        "cid": cid, "track": track, "seed": seed, "init_sha256": init_sha,
        "payload_bytes": payload_bytes, "elapsed_ns": elapsed_list,
        "peak_bytes": peak_list, "heldout_bpb": bpb_list, "steps": steps_list,
    }))


def replay_saved_envelope():
    env = json.loads((WORK / "REAL-1P4M-PROMOTION-ENVELOPE.json").read_text())
    body = env["body"]
    workload = body["workload"]
    workload_hash = body["workload_sha256"]
    hw_sha = workload["hardware_profile_sha256"]
    now_unix = body["measured_unix"]
    rdir = WORK / "planner-receipts"
    receipts_map = {
        r["id"]: (
            str(rdir / f"{r['id']}.measurement.json"),
            str(rdir / f"{r['id']}.parity.json"),
            str(rdir / f"{r['id']}.trace.json"),
        )
        for r in body["records"]
    }
    dso_path = PLANNER_DIR / "neural-quality.so"
    native_policy = Q.Native(str(dso_path), Q.filehash(dso_path))
    loaded_records, refused = Q.load_profile(env, workload_hash, hw_sha, receipts_map, now=now_unix)
    assert len(loaded_records) == 4 and len(refused) == 0, f"Unexpected refusal: {refused}"
    peaks = {x["id"]: x["peak_score"] for x in loaded_records}
    min_peak, max_peak = min(peaks.values()), max(peaks.values())
    reserve = 16 * 1024 * 1024
    generous_budget = max_peak + 64 * 1024 * 1024
    tight_budget = min_peak + reserve + 1 * 1024 * 1024
    evaluations = []
    for label, obj_mode, tol_ubpb, budget in [
        ("strict_tol0_quality_generous", 1, 0, generous_budget),
        ("strict_tol0_speed_generous", 2, 0, generous_budget),
        ("strict_tol0_peak_generous", 3, 0, generous_budget),
        ("strict_tol0_instructions_generous", 4, 0, generous_budget),
        ("strict_tol0_peak_tight_ram", 3, 0, tight_budget),
        ("tol_25mbpb_speed_generous", 2, 25_000, generous_budget),
        ("tol_25mbpb_instructions_generous", 4, 25_000, generous_budget),
    ]:
        res = Q.choose(loaded_records, policy=native_policy, budget=budget, reserve=reserve, available=budget, objective=obj_mode, tol=tol_ubpb)
        evaluations.append({"scenario": label, "mode": obj_mode, "tol_micro_bpb": tol_ubpb, "budget_bytes": budget, "result": res})
        print(f"  REPLAY {label:36s} -> chosen={str(res['chosen']):32s} | eligible={[a['id'] for a in res['audit'] if a['eligible']]} | pareto_4d={res['pareto_includes_instruction_count']}", flush=True)
    out_summary = {
        "n_params": 1394112,
        "model_config": MODEL_CFG,
        "workload": workload,
        "workload_sha256": workload_hash,
        "neural_quality_dso_sha256": Q.filehash(dso_path),
        "stable_opt_dso_sha256": Q.filehash(DSO_PATH),
        "loaded_candidates": [r["id"] for r in loaded_records],
        "refused": refused,
        "candidate_scores": [
            {
                "id": r["id"],
                "quality_score_ubpb": r["quality_score"],
                "ns_score": r["ns_score"],
                "peak_score_bytes": r["peak_score"],
                "instruction_trace": r["instruction_trace"],
                "payload_bytes": r["payload_bytes"],
            }
            for r in loaded_records
        ],
        "evaluations": evaluations,
    }
    (WORK / "REAL-1P4M-PROMOTION-QUALIFICATION.json").write_text(json.dumps(out_summary, indent=2) + "\n")
    print("SAVED REAL-1P4M-PROMOTION-QUALIFICATION.json")


def main():
    if len(sys.argv) >= 2 and sys.argv[1] == "--worker":
        run_worker()
        return
    if len(sys.argv) >= 2 and sys.argv[1] == "--replay-envelope":
        replay_saved_envelope()
        return

    print("=== [1/4] Pinning 1.394M-param locked-test seed initializations ===", flush=True)
    init_meta = json.loads(subprocess.check_output([sys.executable, __file__, "--worker", "init_hashes"], text=True, timeout=60))
    n_params = init_meta["n_params"]
    print(f"Model params: {n_params:,}", flush=True)

    dso_sha = Q.filehash(DSO_PATH)
    hw_profile = {
        "machine": platform.machine(),
        "node": platform.node(),
        "torch_threads": 4,
        "stable_opt_dso_sha256": dso_sha,
    }
    hw_sha = sha_bytes(canon(hw_profile))
    trainer_proto = {
        "batch_size": BATCH_SIZE, "seq_len": SEQ_LEN, "repeats": REPEATS,
        "horizon_steps": HORIZON_STEPS, "warmup_steps": WARMUP_STEPS,
        "token_budget": TOKEN_BUDGET, "wall_budget_ns": WALL_BUDGET_NS,
        "locked_test_disjoint_from_dev_seed9510": True,
        "isolated_subprocess_per_candidate_track_seed": True,
    }
    workload = {
        "model_config_sha256": sha_bytes(canon({**MODEL_CFG, "n_params": n_params})),
        "trainer_protocol_sha256": sha_bytes(canon(trainer_proto)),
        "train_manifest_sha256": Q.filehash(TRAIN_FILE),
        "heldout_manifest_sha256": Q.filehash(LOCKED_TEST_FILE),
        "seed_init_sha256": init_meta["seed_init_sha256"],
        "precision": "fp32",
        "token_budget": TOKEN_BUDGET,
        "wall_budget_ns": WALL_BUDGET_NS,
        "hardware_profile_sha256": hw_sha,
    }
    workload_hash = sha_bytes(canon(workload))

    lib = load_lib()
    receipt_dir = WORK / "planner-receipts"
    receipt_dir.mkdir(exist_ok=True)
    records = []
    receipts_map = {}

    print("=== [2/4] Verifying exact parity & real ptrace dynamic instruction counts ===", flush=True)
    pre_meta = {}
    for cid in ORDER:
        cfg = CANDIDATES[cid]
        impl_sha = sha_bytes(canon({"dso_sha256": dso_sha, "kind": cfg["kind"], "trace_kind": cfg["trace_kind"]}))
        cfg_sha = sha_bytes(canon(cfg))
        parity_field, parity_bytes = check_candidate_parity(lib, cid, cfg, workload_hash, impl_sha, cfg_sha)
        trace_field, trace_bytes = measure_ptrace_instructions(cid, cfg["trace_kind"], workload_hash, impl_sha, cfg_sha)
        pre_meta[cid] = (impl_sha, cfg_sha, parity_field, parity_bytes, trace_field, trace_bytes)
        print(f"  [{cid:32s}] exact parity PASS | ptrace dyn insns (256 elems) = {trace_field['counts']}", flush=True)

    print("=== [3/4] Running 72 isolated 1.394M-param runs on LOCKED TEST split (seeds 9511,9512,9513) ===", flush=True)
    for cid in ORDER:
        impl_sha, cfg_sha, parity_field, parity_bytes, trace_field, trace_bytes = pre_meta[cid]
        mp = receipt_dir / f"{cid}.measurement.json"
        pp = receipt_dir / f"{cid}.parity.json"
        tp = receipt_dir / f"{cid}.trace.json"
        tracks = {"equal_tokens": [], "equal_wall": []}
        payload_bytes = 0
        for track in ("equal_tokens", "equal_wall"):
            for seed in SEEDS:
                out = json.loads(subprocess.check_output(
                    [sys.executable, __file__, "--worker", "train", cid, track, str(seed)],
                    text=True, timeout=120
                ))
                payload_bytes = out["payload_bytes"]
                row = {
                    "seed": seed,
                    "init_sha256": out["init_sha256"],
                    "heldout_manifest_sha256": workload["heldout_manifest_sha256"],
                    "workload_sha256": workload_hash,
                    "elapsed_ns": out["elapsed_ns"],
                    "peak_bytes": out["peak_bytes"],
                    "heldout_bpb": out["heldout_bpb"],
                }
                if track == "equal_tokens":
                    row["tokens"] = TOKEN_BUDGET
                else:
                    row["budget_ns"] = WALL_BUDGET_NS
                tracks[track].append(row)
                print(
                    f"    {cid:32s} | {track:12s} | seed={seed} | bpb={out['heldout_bpb']} | "
                    f"steps={out['steps']} | ms={[round(x/1e6, 1) for x in out['elapsed_ns']]} | "
                    f"peak_MiB={[round(x/1048576, 1) for x in out['peak_bytes']]}",
                    flush=True,
                )

        body_rec = {
            "id": cid,
            "workload_sha256": workload_hash,
            "implementation_sha256": impl_sha,
            "optimizer_config_sha256": cfg_sha,
            "measured_unix": int(time.time()),
            "payload_bytes": payload_bytes,
            "tracks": tracks,
            "instruction_trace": trace_field,
        }
        meas_bytes = canon(body_rec)
        full_rec = dict(body_rec, measurement_receipt_sha256=sha_bytes(meas_bytes), parity=parity_field)
        records.append(full_rec)
        mp.write_bytes(meas_bytes)
        pp.write_bytes(parity_bytes)
        tp.write_bytes(trace_bytes)
        receipts_map[cid] = (str(mp), str(pp), str(tp))

    now_unix = int(time.time())
    envelope = Q.sealed({
        "schema": "neural-optimizer-quality-v1",
        "workload": workload,
        "workload_sha256": workload_hash,
        "measured_unix": now_unix,
        "baseline_id": ORDER[0],
        "records": records,
    })
    (WORK / "REAL-1P4M-PROMOTION-ENVELOPE.json").write_text(json.dumps(envelope, indent=2) + "\n")

    print("=== [4/4] Plugging REAL 1.394M-param locked-test receipts into UNMODIFIED neural-quality.so ===", flush=True)
    dso_path = PLANNER_DIR / "neural-quality.so"
    native_policy = Q.Native(str(dso_path), Q.filehash(dso_path))
    loaded_records, refused = Q.load_profile(envelope, workload_hash, hw_sha, receipts_map, now=now_unix)
    print(f"Loaded {len(loaded_records)} real candidates, refused={refused}", flush=True)
    assert len(loaded_records) == 4 and len(refused) == 0, f"Unexpected refusal: {refused}"

    peaks = {x["id"]: x["peak_score"] for x in loaded_records}
    min_peak = min(peaks.values())
    max_peak = max(peaks.values())
    reserve = 16 * 1024 * 1024
    generous_budget = max_peak + 64 * 1024 * 1024
    tight_budget = min_peak + reserve + 1 * 1024 * 1024  # fits lowest-peak candidate(s), excludes highest-peak AdamW!

    evaluations = []
    for label, obj_mode, tol_ubpb, budget in [
        ("strict_tol0_quality_generous", 1, 0, generous_budget),
        ("strict_tol0_speed_generous", 2, 0, generous_budget),
        ("strict_tol0_peak_generous", 3, 0, generous_budget),
        ("strict_tol0_instructions_generous", 4, 0, generous_budget),
        ("strict_tol0_peak_tight_ram", 3, 0, tight_budget),
        ("tol_25mbpb_speed_generous", 2, 25_000, generous_budget),
        ("tol_25mbpb_instructions_generous", 4, 25_000, generous_budget),
    ]:
        res = Q.choose(
            loaded_records,
            policy=native_policy,
            budget=budget,
            reserve=reserve,
            available=budget,
            objective=obj_mode,
            tol=tol_ubpb,
        )
        evaluations.append({"scenario": label, "mode": obj_mode, "tol_micro_bpb": tol_ubpb, "budget_bytes": budget, "result": res})
        print(
            f"  SCENARIO {label:36s} -> chosen={str(res['chosen']):32s} | "
            f"eligible={[a['id'] for a in res['audit'] if a['eligible']]} | "
            f"pareto_4d={res['pareto_includes_instruction_count']}",
            flush=True,
        )

    out_summary = {
        "n_params": n_params,
        "model_config": MODEL_CFG,
        "workload": workload,
        "workload_sha256": workload_hash,
        "neural_quality_dso_sha256": Q.filehash(dso_path),
        "stable_opt_dso_sha256": dso_sha,
        "loaded_candidates": [r["id"] for r in loaded_records],
        "refused": refused,
        "candidate_scores": [
            {
                "id": r["id"],
                "quality_score_ubpb": r["quality_score"],
                "ns_score": r["ns_score"],
                "peak_score_bytes": r["peak_score"],
                "instruction_trace": r["instruction_trace"],
                "payload_bytes": r["payload_bytes"],
            }
            for r in loaded_records
        ],
        "evaluations": evaluations,
    }
    (WORK / "REAL-1P4M-PROMOTION-QUALIFICATION.json").write_text(json.dumps(out_summary, indent=2) + "\n")
    print("SAVED REAL-1P4M-PROMOTION-QUALIFICATION.json", flush=True)


if __name__ == "__main__":
    main()
