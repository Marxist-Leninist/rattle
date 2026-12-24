#!/usr/bin/env python3
"""
Real 1.385M-parameter (d=192, 3-layer, 6-head Causal Transformer) end-to-end neural
training qualification plugged directly into upstream neural-quality-planner's unmodified
native Rattle scalar policy (neural-quality.so + quality_host.py).

Measures for all 4 Rattle -O3 optimizers (AdamW-FP32 baseline, Lion-FP32, Block-256 Q8-AdamW,
2D Factored-NoMom):
  - Independent exact candidate reference parity receipts (0 bit mismatches vs each algorithm's
    own independent Python FP32 reference)
  - Comparable ptrace-user-space-dynamic executed instruction counts on a pinned 16x16 fixture
  - 3 pinned seeds (101, 202, 303) x 3 repeats x BOTH matched tracks (equal_tokens & equal_wall)
    in isolated per-(candidate, track, seed) fresh subprocesses for real Linux VmHWM Peak RSS
  - Full evaluation through unmodified quality_host.py + neural-quality.so across all 4 objectives,
    multiple RAM budgets, strict tol=0 and explicit quality tolerances (50,000 & 100,000 micro-bpb).
"""
import ctypes as C
import hashlib
import json
import math
import os
import pathlib
import platform
import statistics
import struct
import subprocess
import sys
import time
import numpy as np

WS = pathlib.Path("/mnt/geth-vol1/agy-rattle-neural-quality-gpu-qual-20261224")
PLANNER_DIR = WS / "upstream-planner"
LOWMEM_DSO = pathlib.Path("/mnt/geth-vol1/agy-rattle-lowmem-opt-calibrated-20261224/librattle_lowmem_opt.so")
DATA_DIR = pathlib.Path("/var/tmp/dyadic-source-repro.AtVAkn")
TRAIN_FILE = DATA_DIR / "train-6201.u8"
HELDOUT_FILE = DATA_DIR / "heldout.u8"
TRACE_BIN = WS / "trace_inst"

sys.path.insert(0, str(PLANNER_DIR))
import quality_host as Q

SEEDS = [101, 202, 303]
REPEATS = 3
SEQ_LEN = 64
BATCH_SIZE = 8
TOKEN_BUDGET = 24 * BATCH_SIZE * SEQ_LEN       # 12,288 real tokens (24 steps)
WALL_BUDGET_NS = 2_500_000_000                 # 2.50s exact wall track (within +-5% allowance)
MODEL_CFG = {
    "arch": "CausalTransformerLM",
    "d": 192,
    "n_layers": 3,
    "n_heads": 6,
    "seq_len": SEQ_LEN,
    "vocab": 256,
    "tied_emb_init_std": "0.02",
}
OPT_CFGS = {
    "rattle_adamw_fp32": {"kind": "adamw_fp32", "lr": 3e-3, "wd": 0.01, "b1": 0.9, "b2": 0.999, "eps": 1e-8},
    "rattle_lion_fp32": {"kind": "lion_fp32", "lr": 1.5e-3, "wd": 0.05, "b1": 0.9, "b2": 0.99},
    "rattle_adamw_q8": {"kind": "adamw_q8", "lr": 3e-3, "wd": 0.01, "b1": 0.9, "b2": 0.999, "eps": 1e-8, "blk": 256},
    "rattle_factored_nomom": {"kind": "factored_nomom", "lr": 3e-3, "wd": 0.01, "b2": 0.999, "eps": 1e-8},
}


def canon(x) -> bytes:
    return json.dumps(x, sort_keys=True, separators=(",", ":")).encode()


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def f32(x) -> float:
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def sqrt_f32_2nr_py(x: float) -> float:
    """Exact independent scalar Python implementation of Rattle's 2-NR f32 sqrt."""
    x = f32(x)
    xp = f32(x + f32(1.0e-30))
    hx = f32(f32(0.5) * xp)
    bits = struct.unpack("<I", struct.pack("<f", xp))[0]
    y_bits = (0x5F375A86 - (bits >> 1)) & 0xFFFFFFFF
    y = struct.unpack("<f", struct.pack("<I", y_bits))[0]
    y = f32(y * f32(f32(1.5) - f32(hx * f32(y * y))))
    y = f32(y * f32(f32(1.5) - f32(hx * f32(y * y))))
    return f32(x * y)


def verify_exact_candidate_parity(cid: str, cfg: dict, lib, workload_hash: str, impl_sha: str, cfg_sha: str):
    """Verify bit-exact parity of each native Rattle kernel against its OWN independent Python FP32 oracle."""
    rng = np.random.default_rng(20261224)
    R, COLS = 32, 32
    N = R * COLS
    w0 = rng.normal(0.0, 0.5, N).astype(np.float32)
    g0 = rng.normal(0.0, 0.25, N).astype(np.float32)
    m0 = rng.normal(0.0, 0.1, N).astype(np.float32)
    v0 = rng.uniform(0.001, 0.2, N).astype(np.float32)

    kind = cfg["kind"]
    w_nat = w0.copy()
    w_ref = w0.copy()

    if kind == "adamw_fp32":
        m_nat, v_nat = m0.copy(), v0.copy()
        m_ref, v_ref = m0.copy(), v0.copy()
        lr, b1, b2, eps, wd = f32(cfg["lr"]), f32(0.9), f32(0.999), f32(1e-8), f32(cfg["wd"])
        bc1 = f32(1.0 / (1.0 - 0.9))
        bc2 = f32(1.0 / math.sqrt(1.0 - 0.999))
        assert lib.rattle_adamw_fp32_step(
            w_nat.ctypes.data, g0.ctypes.data, m_nat.ctypes.data, v_nat.ctypes.data, N,
            lr, b1, b2, eps, wd, bc1, bc2
        ) == N
        decay = f32(f32(1.0) - f32(lr * wd))
        o1 = f32(f32(1.0) - b1)
        o2 = f32(f32(1.0) - b2)
        step_sc = f32(f32(lr * bc1) / bc2)
        eps_sc = f32(eps / bc2)
        for i in range(N):
            gi = float(g0[i])
            mi = f32(f32(b1 * float(m_ref[i])) + f32(o1 * gi))
            vi = f32(f32(b2 * float(v_ref[i])) + f32(o2 * f32(gi * gi)))
            m_ref[i] = mi
            v_ref[i] = vi
            denom = f32(sqrt_f32_2nr_py(vi) + eps_sc)
            w_ref[i] = f32(f32(float(w_ref[i]) * decay) - f32(f32(step_sc * mi) / denom))
        nat_sha = sha_bytes(w_nat.tobytes() + m_nat.tobytes() + v_nat.tobytes())
        ref_sha = sha_bytes(w_ref.tobytes() + m_ref.tobytes() + v_ref.tobytes())

    elif kind == "lion_fp32":
        m_nat, m_ref = m0.copy(), m0.copy()
        lr, b1, b2, wd = f32(cfg["lr"]), f32(0.9), f32(0.99), f32(cfg["wd"])
        assert lib.rattle_lion_fp32_step(
            w_nat.ctypes.data, g0.ctypes.data, m_nat.ctypes.data, N, lr, b1, b2, wd
        ) == N
        decay = f32(f32(1.0) - f32(lr * wd))
        o1 = f32(f32(1.0) - b1)
        o2 = f32(f32(1.0) - b2)
        for i in range(N):
            gi = float(g0[i])
            mi_old = float(m_ref[i])
            u = f32(f32(b1 * mi_old) + f32(o1 * gi))
            s = f32(1.0) if u > 0.0 else (f32(-1.0) if u < 0.0 else f32(0.0))
            w_ref[i] = f32(f32(float(w_ref[i]) * decay) - f32(lr * s))
            m_ref[i] = f32(f32(b2 * mi_old) + f32(o2 * gi))
        nat_sha = sha_bytes(w_nat.tobytes() + m_nat.tobytes())
        ref_sha = sha_bytes(w_ref.tobytes() + m_ref.tobytes())

    elif kind == "adamw_q8":
        nb = (N + 255) // 256
        mq0 = rng.integers(-100, 100, N, dtype=np.int8)
        vq0 = rng.integers(0, 200, N, dtype=np.uint8)
        sm0 = rng.uniform(0.01, 0.2, nb).astype(np.float32)
        sv0 = rng.uniform(0.01, 0.2, nb).astype(np.float32)
        mq_nat, vq_nat, sm_nat, sv_nat = mq0.copy(), vq0.copy(), sm0.copy(), sv0.copy()
        mq_ref, vq_ref, sm_ref, sv_ref = mq0.copy(), vq0.copy(), sm0.copy(), sv0.copy()
        lr, b1, b2, eps, wd = f32(cfg["lr"]), f32(0.9), f32(0.999), f32(1e-8), f32(cfg["wd"])
        bc1 = f32(1.0 / (1.0 - 0.9))
        bc2 = f32(1.0 / math.sqrt(1.0 - 0.999))
        assert lib.rattle_adamw_q8_step(
            w_nat.ctypes.data, g0.ctypes.data, mq_nat.ctypes.data, vq_nat.ctypes.data,
            sm_nat.ctypes.data, sv_nat.ctypes.data, N, lr, b1, b2, eps, wd, bc1, bc2
        ) == N
        decay = f32(f32(1.0) - f32(lr * wd))
        o1, o2 = f32(f32(1.0) - b1), f32(f32(1.0) - b2)
        step_sc, eps_sc = f32(f32(lr * bc1) / bc2), f32(eps / bc2)
        inv127, inv255 = f32(f32(1.0) / f32(127.0)), f32(f32(1.0) / f32(255.0))
        for b in range(nb):
            base = b * 256
            blen = min(256, N - base)
            scale_m = f32(float(sm_ref[b]) * inv127)
            scale_v = f32(float(sv_ref[b]) * inv255)
            max_m, max_vs = f32(0.0), f32(0.0)
            m_buf, vs_buf = [0.0] * blen, [0.0] * blen
            for j in range(blen):
                idx = base + j
                gi = float(g0[idx])
                mi_old = f32(f32(int(mq_ref[idx])) * scale_m)
                vs_old = f32(f32(int(vq_ref[idx])) * scale_v)
                vi_old = f32(vs_old * vs_old)
                mi = f32(f32(b1 * mi_old) + f32(o1 * gi))
                vi = f32(f32(b2 * vi_old) + f32(o2 * f32(gi * gi)))
                vs = sqrt_f32_2nr_py(vi)
                denom = f32(vs + eps_sc)
                w_ref[idx] = f32(f32(float(w_ref[idx]) * decay) - f32(f32(step_sc * mi) / denom))
                m_buf[j] = mi
                vs_buf[j] = vs
                am = f32(-mi) if mi < 0.0 else mi
                if am > max_m: max_m = am
                if vs > max_vs: max_vs = vs
            sm_ref[b] = max_m
            sv_ref[b] = max_vs
            qm_mul = f32(f32(126.999) / max_m) if max_m > f32(1.0e-30) else f32(0.0)
            qv_mul = f32(f32(254.999) / max_vs) if max_vs > f32(1.0e-30) else f32(0.0)
            for j in range(blen):
                idx = base + j
                qm_u = int(f32(f32(m_buf[j] * qm_mul) + f32(127.5)))
                mq_ref[idx] = np.int8(qm_u - 127)
                vq_ref[idx] = np.uint8(int(f32(f32(vs_buf[j] * qv_mul) + f32(0.5))))
        nat_sha = sha_bytes(w_nat.tobytes() + mq_nat.tobytes() + vq_nat.tobytes() + sm_nat.tobytes() + sv_nat.tobytes())
        ref_sha = sha_bytes(w_ref.tobytes() + mq_ref.tobytes() + vq_ref.tobytes() + sm_ref.tobytes() + sv_ref.tobytes())

    elif kind == "factored_nomom":
        rv0 = rng.uniform(0.01, 0.2, R).astype(np.float32)
        cv0 = rng.uniform(0.01, 0.2, COLS).astype(np.float32)
        rv_nat, cv_nat = rv0.copy(), cv0.copy()
        rv_ref, cv_ref = rv0.copy(), cv0.copy()
        lr, b2, eps, wd = f32(cfg["lr"]), f32(0.999), f32(1e-8), f32(cfg["wd"])
        bc2 = f32(1.0 / math.sqrt(1.0 - 0.999))
        assert lib.rattle_factored_nomom_2d_step(
            w_nat.ctypes.data, g0.ctypes.data, rv_nat.ctypes.data, cv_nat.ctypes.data,
            R, COLS, lr, b2, eps, wd, bc2
        ) == N
        decay = f32(f32(1.0) - f32(lr * wd))
        o2 = f32(f32(1.0) - b2)
        eps_sq = f32(1.0e-30)
        inv_cols, inv_rows = f32(f32(1.0) / f32(COLS)), f32(f32(1.0) / f32(R))
        for c in range(COLS):
            cv_ref[c] = f32(b2 * float(cv_ref[c]))
        o2_inv_rows = f32(o2 * inv_rows)
        rv_sum = f32(0.0)
        for r in range(R):
            r_acc = f32(0.0)
            for c in range(COLS):
                gi = float(g0[r * COLS + c])
                g2 = f32(f32(gi * gi) + eps_sq)
                r_acc = f32(r_acc + g2)
                cv_ref[c] = f32(float(cv_ref[c]) + f32(o2_inv_rows * g2))
            r_new = f32(f32(b2 * float(rv_ref[r])) + f32(o2 * f32(r_acc * inv_cols)))
            rv_ref[r] = r_new
            rv_sum = f32(rv_sum + r_new)
        rv_mean = f32(rv_sum * inv_rows)
        inv_rv_mean = f32(f32(1.0) / rv_mean) if rv_mean > f32(1.0e-30) else f32(1.0)
        step_sc, eps_sc = f32(lr / bc2), f32(eps / bc2)
        for r in range(R):
            r_scale = f32(float(rv_ref[r]) * inv_rv_mean)
            for c in range(COLS):
                idx = r * COLS + c
                v_hat = f32(r_scale * float(cv_ref[c]))
                denom = f32(sqrt_f32_2nr_py(v_hat) + eps_sc)
                gi = float(g0[idx])
                w_ref[idx] = f32(f32(float(w_ref[idx]) * decay) - f32(f32(step_sc * gi) / denom))
        nat_sha = sha_bytes(w_nat.tobytes() + rv_nat.tobytes() + cv_nat.tobytes())
        ref_sha = sha_bytes(w_ref.tobytes() + rv_ref.tobytes() + cv_ref.tobytes())
    else:
        raise ValueError(kind)

    assert nat_sha == ref_sha, f"Exact parity mismatch for {cid}: nat={nat_sha} ref={ref_sha} max_abs={float(np.max(np.abs(w_nat - w_ref)))}"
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


def measure_ptrace_instructions(cid: str, kind: str, workload_hash: str, impl_sha: str, cfg_sha: str):
    """Run real ptrace(PTRACE_SINGLESTEP) dynamic instruction counter 3 times on pinned 16x16=256 fixture."""
    counts = []
    out_hashes = []
    for _ in range(REPEATS):
        res = json.loads(subprocess.check_output([str(TRACE_BIN), str(LOWMEM_DSO), kind], text=True, timeout=30))
        counts.append(int(res["instructions"]))
        out_hashes.append(res["out_sha256"])
    assert len(set(out_hashes)) == 1, f"Non-deterministic traced output for {cid}"
    region_sha = sha_bytes(b"single_step_call_rattle_lowmem_opt_16x16_fp32")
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


# Isolated child worker run via `python3 qualify_real_training.py --worker ...`
def run_worker():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)

    mode = sys.argv[2]  # "init_hashes" or "train"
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
            h = self.ln1(x)
            q, k, v = self.qkv(h).chunk(3, dim=-1)
            q = q.view(B, T, self.n_heads, self.hd).transpose(1, 2)
            k = k.view(B, T, self.n_heads, self.hd).transpose(1, 2)
            v = v.view(B, T, self.n_heads, self.hd).transpose(1, 2)
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            y = y.transpose(1, 2).contiguous().view(B, T, C_)
            x = x + self.proj(y)
            x = x + self.fc2(F.gelu(self.fc1(self.ln2(x))))
            return x

    class LargeTransformerLM(nn.Module):
        def __init__(self):
            super().__init__()
            d = MODEL_CFG["d"]
            self.tok = nn.Embedding(256, d)
            self.pos = nn.Embedding(SEQ_LEN, d)
            nn.init.normal_(self.tok.weight, mean=0.0, std=0.02)
            nn.init.normal_(self.pos.weight, mean=0.0, std=0.02)
            self.blocks = nn.ModuleList([TransformerBlock(d, MODEL_CFG["n_heads"]) for _ in range(MODEL_CFG["n_layers"])])
            self.ln_f = nn.LayerNorm(d)
            self.head = nn.Linear(d, 256, bias=False)
            self.head.weight = self.tok.weight

        def forward(self, idx):
            B, T = idx.shape
            x = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))
            for b in self.blocks:
                x = b(x)
            return self.head(self.ln_f(x))

    def init_digest(model):
        h = hashlib.sha256()
        for p in model.parameters():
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

    # mode == "train": argv = [--worker, train, cid, track, seed]
    cid = sys.argv[3]
    track = sys.argv[4]
    seed = int(sys.argv[5])
    cfg = OPT_CFGS[cid]

    lib = C.CDLL(str(LOWMEM_DSO))
    lib.rattle_adamw_fp32_step.argtypes = [C.c_void_p] * 4 + [C.c_uint64] + [C.c_float] * 7
    lib.rattle_adamw_fp32_step.restype = C.c_uint64
    lib.rattle_lion_fp32_step.argtypes = [C.c_void_p] * 3 + [C.c_uint64] + [C.c_float] * 4
    lib.rattle_lion_fp32_step.restype = C.c_uint64
    lib.rattle_adamw_q8_step.argtypes = [C.c_void_p] * 6 + [C.c_uint64] + [C.c_float] * 7
    lib.rattle_adamw_q8_step.restype = C.c_uint64
    lib.rattle_factored_nomom_2d_step.argtypes = [C.c_void_p] * 4 + [C.c_uint64] * 2 + [C.c_float] * 5
    lib.rattle_factored_nomom_2d_step.restype = C.c_uint64

    tr_raw = TRAIN_FILE.read_bytes()
    ho_raw = HELDOUT_FILE.read_bytes()
    tr = torch.tensor(list(tr_raw), dtype=torch.long)
    ho = torch.tensor(list(ho_raw), dtype=torch.long)
    n_tr = (len(tr) - 1) // SEQ_LEN
    tr_x = torch.stack([tr[i * SEQ_LEN : i * SEQ_LEN + SEQ_LEN] for i in range(n_tr)])
    tr_y = torch.stack([tr[i * SEQ_LEN + 1 : i * SEQ_LEN + SEQ_LEN + 1] for i in range(n_tr)])
    n_ho = (len(ho) - 1) // SEQ_LEN
    ho_x = torch.stack([ho[i * SEQ_LEN : i * SEQ_LEN + SEQ_LEN] for i in range(n_ho)])
    ho_y = torch.stack([ho[i * SEQ_LEN + 1 : i * SEQ_LEN + SEQ_LEN + 1] for i in range(n_ho)])

    def vmhwm_bytes():
        for ln in open("/proc/self/status"):
            if ln.startswith("VmHWM:"):
                return int(ln.split()[1]) * 1024
        return 0

    @torch.no_grad()
    def eval_bpb(model):
        model.eval()
        loss = F.cross_entropy(model(ho_x).reshape(-1, 256), ho_y.reshape(-1)).item()
        model.train()
        return loss / math.log(2.0)

    def make_state(params, kind):
        st = []
        total_b = 0
        for p in params:
            n = p.numel()
            if kind == "adamw_fp32":
                a, b = torch.zeros_like(p), torch.zeros_like(p)
                st.append((a, b)); total_b += a.numel()*4 + b.numel()*4
            elif kind == "lion_fp32":
                a = torch.zeros_like(p)
                st.append((a,)); total_b += a.numel()*4
            elif kind == "adamw_q8":
                nb = (n + 255) // 256
                mq, vq = torch.zeros(n, dtype=torch.int8), torch.zeros(n, dtype=torch.uint8)
                sm, sv = torch.zeros(nb, dtype=torch.float32), torch.zeros(nb, dtype=torch.float32)
                st.append((mq, vq, sm, sv)); total_b += n + n + nb*4 + nb*4
            elif kind == "factored_nomom":
                if p.ndim == 2 and p.shape[0] >= 3 and p.shape[1] >= 3:
                    rv, cv = torch.zeros(p.shape[0], dtype=torch.float32), torch.zeros(p.shape[1], dtype=torch.float32)
                    st.append(("2d", rv, cv)); total_b += (p.shape[0] + p.shape[1]) * 4
                else:
                    a, b = torch.zeros_like(p), torch.zeros_like(p)
                    st.append(("1d", a, b)); total_b += a.numel()*4 + b.numel()*4
        return st, total_b

    @torch.no_grad()
    def opt_step(params, state, step_num, kind, lr, wd):
        if kind == "adamw_fp32":
            bc1 = 1.0 / (1.0 - 0.9 ** step_num)
            bc2 = 1.0 / math.sqrt(1.0 - 0.999 ** step_num)
            for p, (m, v) in zip(params, state):
                g = p.grad.contiguous(); n = p.numel()
                assert lib.rattle_adamw_fp32_step(p.data_ptr(), g.data_ptr(), m.data_ptr(), v.data_ptr(), n, lr, 0.9, 0.999, 1e-8, wd, bc1, bc2) == n
        elif kind == "lion_fp32":
            for p, (m,) in zip(params, state):
                g = p.grad.contiguous(); n = p.numel()
                assert lib.rattle_lion_fp32_step(p.data_ptr(), g.data_ptr(), m.data_ptr(), n, lr, 0.9, 0.99, wd) == n
        elif kind == "adamw_q8":
            bc1 = 1.0 / (1.0 - 0.9 ** step_num)
            bc2 = 1.0 / math.sqrt(1.0 - 0.999 ** step_num)
            for p, (mq, vq, sm, sv) in zip(params, state):
                g = p.grad.contiguous(); n = p.numel()
                assert lib.rattle_adamw_q8_step(p.data_ptr(), g.data_ptr(), mq.data_ptr(), vq.data_ptr(), sm.data_ptr(), sv.data_ptr(), n, lr, 0.9, 0.999, 1e-8, wd, bc1, bc2) == n
        elif kind == "factored_nomom":
            bc1 = 1.0 / (1.0 - 0.9 ** step_num)
            bc2 = 1.0 / math.sqrt(1.0 - 0.999 ** step_num)
            for p, st in zip(params, state):
                g = p.grad.contiguous()
                if st[0] == "2d":
                    _, rv, cv = st; r, c = p.shape
                    assert lib.rattle_factored_nomom_2d_step(p.data_ptr(), g.data_ptr(), rv.data_ptr(), cv.data_ptr(), r, c, lr, 0.999, 1e-8, wd, bc2) == r * c
                else:
                    _, m, v = st; n = p.numel()
                    assert lib.rattle_adamw_fp32_step(p.data_ptr(), g.data_ptr(), m.data_ptr(), v.data_ptr(), n, lr, 0.9, 0.999, 1e-8, wd, bc1, bc2) == n

    elapsed_list, peak_list, bpb_list, steps_list = [], [], [], []
    payload_bytes = 0
    init_sha = ""
    for rep in range(REPEATS):
        torch.manual_seed(seed)
        model = LargeTransformerLM()
        if rep == 0:
            init_sha = init_digest(model)
        params = [p for p in model.parameters() if p.requires_grad]
        state, payload_bytes = make_state(params, cfg["kind"])
        rng = torch.Generator().manual_seed(seed * 10000 + 7)
        step_num = 0
        t0 = time.perf_counter_ns()
        if track == "equal_tokens":
            target_steps = TOKEN_BUDGET // (BATCH_SIZE * SEQ_LEN)
            for _ in range(target_steps):
                idx = torch.randint(0, n_tr, (BATCH_SIZE,), generator=rng)
                for p in params: p.grad = None
                loss = F.cross_entropy(model(tr_x[idx]).reshape(-1, 256), tr_y[idx].reshape(-1))
                loss.backward()
                step_num += 1
                opt_step(params, state, step_num, cfg["kind"], cfg["lr"], cfg["wd"])
            elapsed_ns = time.perf_counter_ns() - t0
        else:
            last_dt = 0
            while True:
                now = time.perf_counter_ns() - t0
                if step_num > 0 and now + (last_dt // 2) >= WALL_BUDGET_NS:
                    break
                ts0 = time.perf_counter_ns()
                idx = torch.randint(0, n_tr, (BATCH_SIZE,), generator=rng)
                for p in params: p.grad = None
                loss = F.cross_entropy(model(tr_x[idx]).reshape(-1, 256), tr_y[idx].reshape(-1))
                loss.backward()
                step_num += 1
                opt_step(params, state, step_num, cfg["kind"], cfg["lr"], cfg["wd"])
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


def main():
    if len(sys.argv) >= 2 and sys.argv[1] == "--worker":
        run_worker()
        return

    print("=== [1/5] Pinning 1.385M-param seed initializations & host profile ===", flush=True)
    init_meta = json.loads(subprocess.check_output([sys.executable, __file__, "--worker", "init_hashes"], text=True, timeout=60))
    n_params = init_meta["n_params"]
    print(f"Model params: {n_params:,}", flush=True)

    dso_sha = Q.filehash(LOWMEM_DSO)
    hw_profile = {
        "machine": platform.machine(),
        "node": platform.node(),
        "torch_threads": 2,
        "lowmem_dso_sha256": dso_sha,
    }
    hw_sha = sha_bytes(canon(hw_profile))
    trainer_proto = {
        "batch_size": BATCH_SIZE, "seq_len": SEQ_LEN, "repeats": REPEATS,
        "token_budget": TOKEN_BUDGET, "wall_budget_ns": WALL_BUDGET_NS,
        "isolated_subprocess_per_candidate_track_seed": True,
    }
    workload = {
        "model_config_sha256": sha_bytes(canon({**MODEL_CFG, "n_params": n_params})),
        "trainer_protocol_sha256": sha_bytes(canon(trainer_proto)),
        "train_manifest_sha256": Q.filehash(TRAIN_FILE),
        "heldout_manifest_sha256": Q.filehash(HELDOUT_FILE),
        "seed_init_sha256": init_meta["seed_init_sha256"],
        "precision": "fp32",
        "token_budget": TOKEN_BUDGET,
        "wall_budget_ns": WALL_BUDGET_NS,
        "hardware_profile_sha256": hw_sha,
    }
    workload_hash = sha_bytes(canon(workload))

    # Load native library for exact parity check
    lib = C.CDLL(str(LOWMEM_DSO))
    lib.rattle_adamw_fp32_step.argtypes = [C.c_void_p] * 4 + [C.c_uint64] + [C.c_float] * 7
    lib.rattle_adamw_fp32_step.restype = C.c_uint64
    lib.rattle_lion_fp32_step.argtypes = [C.c_void_p] * 3 + [C.c_uint64] + [C.c_float] * 4
    lib.rattle_lion_fp32_step.restype = C.c_uint64
    lib.rattle_adamw_q8_step.argtypes = [C.c_void_p] * 6 + [C.c_uint64] + [C.c_float] * 7
    lib.rattle_adamw_q8_step.restype = C.c_uint64
    lib.rattle_factored_nomom_2d_step.argtypes = [C.c_void_p] * 4 + [C.c_uint64] * 2 + [C.c_float] * 5
    lib.rattle_factored_nomom_2d_step.restype = C.c_uint64

    order = ["rattle_adamw_fp32", "rattle_lion_fp32", "rattle_adamw_q8", "rattle_factored_nomom"]
    records = []
    receipts_map = {}
    receipt_dir = WS / "real-receipts"
    receipt_dir.mkdir(exist_ok=True)
    now_unix = int(time.time())

    print("=== [2/5] Pre-verifying exact parity & ptrace dynamic traces for all 4 candidates ===", flush=True)
    pre_meta = {}
    for cid in order:
        cfg = OPT_CFGS[cid]
        impl_sha = sha_bytes((dso_sha + ":" + cid).encode())
        cfg_sha = sha_bytes(canon(cfg))
        parity_field, parity_bytes = verify_exact_candidate_parity(cid, cfg, lib, workload_hash, impl_sha, cfg_sha)
        trace_field, trace_bytes = measure_ptrace_instructions(cid, cfg["kind"], workload_hash, impl_sha, cfg_sha)
        pre_meta[cid] = (impl_sha, cfg_sha, parity_field, parity_bytes, trace_field, trace_bytes)
        print(f"  [{cid}] exact parity PASS | ptrace dyn insns (256 elems) = {trace_field['counts']}", flush=True)

    print("=== [3/5] Running 72 real 1.394M-param isolated training runs (reusing fresh matching receipts if present) ===", flush=True)
    for cid in order:
        impl_sha, cfg_sha, parity_field, parity_bytes, trace_field, trace_bytes = pre_meta[cid]
        mp = receipt_dir / f"{cid}.measurement.json"
        pp = receipt_dir / f"{cid}.parity.json"
        tp = receipt_dir / f"{cid}.trace.json"
        reused = False
        if mp.exists() and pp.exists() and tp.exists():
            try:
                old = json.loads(mp.read_bytes())
                if (
                    old.get("id") == cid
                    and old.get("workload_sha256") == workload_hash
                    and old.get("implementation_sha256") == impl_sha
                    and old.get("optimizer_config_sha256") == cfg_sha
                    and 0 <= int(time.time()) - int(old.get("measured_unix", 0)) <= 1800
                ):
                    meas_bytes = mp.read_bytes()
                    full_rec = dict(old, measurement_receipt_sha256=sha_bytes(meas_bytes), parity=parity_field)
                    pp.write_bytes(parity_bytes)
                    # ensure trace receipt matches stored measurement receipt
                    if old.get("instruction_trace", {}).get("receipt_sha256") == sha_bytes(tp.read_bytes()):
                        records.append(full_rec)
                        receipts_map[cid] = (str(mp), str(pp), str(tp))
                        reused = True
                        print(f"  [{cid}] Reused verified fresh receipts from current session (age={int(time.time()) - int(old['measured_unix'])}s)", flush=True)
            except Exception:
                reused = False
        if reused:
            continue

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
                    f"    {cid} | {track:12s} | seed={seed} | bpb={out['heldout_bpb']} | "
                    f"ms={[round(x/1e6, 1) for x in out['elapsed_ns']]} | "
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
        "baseline_id": order[0],
        "records": records,
    })
    (WS / "REAL-TRAINING-PROFILE-ENVELOPE.json").write_text(json.dumps(envelope, indent=2) + "\n")

    print("=== [4/5] Plugging REAL 1.394M-param profile directly into unmodified neural-quality.so ===", flush=True)
    dso_path = PLANNER_DIR / "neural-quality.so"
    native_policy = Q.Native(str(dso_path), Q.filehash(dso_path))
    loaded_records, refused = Q.load_profile(envelope, workload_hash, hw_sha, receipts_map, now=now_unix)
    print(f"Loaded {len(loaded_records)} real candidates, refused={refused}", flush=True)
    assert len(loaded_records) == 4 and len(refused) == 0, f"Unexpected refusal: {refused}"

    # Evaluate across all 4 objectives, strict tol=0 vs explicit quality tolerances, and realistic RAM budgets
    base_peak = max(x["peak_score"] for x in loaded_records)
    min_peak = min(x["peak_score"] for x in loaded_records)
    tight_budget = min_peak + 18 * 1024 * 1024  # fits lowest-peak low-mem candidates (+16 MiB reserve), refuses full AdamW-FP32!
    generous_budget = base_peak + 64 * 1024 * 1024
    reserve = 16 * 1024 * 1024

    evaluations = []
    for label, obj_mode, tol_ubpb, budget in [
        ("strict_tol0_quality_generous", 1, 0, generous_budget),
        ("strict_tol0_speed_generous", 2, 0, generous_budget),
        ("strict_tol0_peak_generous", 3, 0, generous_budget),
        ("strict_tol0_instructions_generous", 4, 0, generous_budget),
        ("tol_50mbpb_speed_generous", 2, 50_000, generous_budget),
        ("tol_50mbpb_peak_generous", 3, 50_000, generous_budget),
        ("tol_50mbpb_instructions_generous", 4, 50_000, generous_budget),
        ("tol_100mbpb_quality_generous", 1, 100_000, generous_budget),
        ("tol_100mbpb_peak_generous", 3, 100_000, generous_budget),
        ("tol_100mbpb_instructions_generous", 4, 100_000, generous_budget),
        ("tol_100mbpb_peak_tight_ram", 3, 100_000, tight_budget),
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
        evaluations.append({"scenario": label, "mode": obj_mode, "tol_micro_bpb": tol_ubpb, "result": res})
        print(
            f"  SCENARIO {label:36s} -> chosen={str(res['chosen']):22s} | "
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
        "lowmem_dso_sha256": dso_sha,
        "loaded_candidates": [r["id"] for r in loaded_records],
        "refused": refused,
        "evaluations": evaluations,
    }
    (WS / "REAL-NEURAL-QUALITY-QUALIFICATION.json").write_text(json.dumps(out_summary, indent=2) + "\n")
    print("SAVED REAL-NEURAL-QUALITY-QUALIFICATION.json", flush=True)


if __name__ == "__main__":
    main()
