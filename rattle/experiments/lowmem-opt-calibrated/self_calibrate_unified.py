#!/usr/bin/env python3
"""
Unified Hardware-Aware Self-Calibrating Low-Memory Rattle Optimizer Suite:
  1. AdamW-FP32      (rattle_adamw_fp32_step,      8.00 B/param state)
  2. Lion-FP32       (rattle_lion_fp32_step,       4.00 B/param state, 0 sqrt/div)
  3. AdamW-Q8        (rattle_adamw_q8_step,        2.03 B/param state, blk=256)
  4. Factored-NoMom  (rattle_factored_nomom_2d_step on 2D matrices + tiny 1D fallback)

Unifies:
  - Fixed proved theoretical state & traffic bounds (from policy.rt via librattle_lowmem_opt.so)
  - Live empirical hardware calibration (fresh isolated subprocesses at 4096x4096 = 16.78M params
    measuring real Linux VmHWM physical Peak RSS & kernel step latency vs theoretical bounds)
  - Stale-profile rejection & automatic recalibration check (rattle_profile_fresh)
  - Scaled ~630K-parameter multi-seed Causal Transformer LM & Gated Dyadic LM wall-clock
    convergence benchmarks on frozen real text
  - Formally proved unified hardware-aware optimizer selection (rattle_unified_select4).
"""
import ctypes as C
import hashlib
import json
import math
import pathlib
import platform
import statistics
import subprocess
import sys
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)
torch.set_num_interop_threads(1)

ROOT = pathlib.Path(__file__).resolve().parent
DATA_DIR = pathlib.Path("/var/tmp/dyadic-source-repro.AtVAkn")
TRAIN_FILE = DATA_DIR / "train-6201.u8"
HELDOUT_FILE = DATA_DIR / "heldout.u8"

lib = C.CDLL(str(ROOT / "librattle_lowmem_opt.so"))
lib.rattle_adamw_fp32_step.argtypes = [C.c_void_p] * 4 + [C.c_uint64] + [C.c_float] * 7
lib.rattle_adamw_fp32_step.restype = C.c_uint64
lib.rattle_lion_fp32_step.argtypes = [C.c_void_p] * 3 + [C.c_uint64] + [C.c_float] * 4
lib.rattle_lion_fp32_step.restype = C.c_uint64
lib.rattle_adamw_q8_step.argtypes = [C.c_void_p] * 6 + [C.c_uint64] + [C.c_float] * 7
lib.rattle_adamw_q8_step.restype = C.c_uint64
lib.rattle_factored_nomom_2d_step.argtypes = [C.c_void_p] * 4 + [C.c_uint64] * 2 + [C.c_float] * 5
lib.rattle_factored_nomom_2d_step.restype = C.c_uint64

lib.rattle_adamw_fp32_state.argtypes = [C.c_uint64]
lib.rattle_adamw_fp32_state.restype = C.c_uint64
lib.rattle_lion_fp32_state.argtypes = [C.c_uint64]
lib.rattle_lion_fp32_state.restype = C.c_uint64
lib.rattle_adamw_q8_state.argtypes = [C.c_uint64, C.c_uint64]
lib.rattle_adamw_q8_state.restype = C.c_uint64
lib.rattle_factored_2d_v_state.argtypes = [C.c_uint64, C.c_uint64]
lib.rattle_factored_2d_v_state.restype = C.c_uint64
lib.rattle_theo_traffic_bytes.argtypes = [C.c_uint64, C.c_uint64]
lib.rattle_theo_traffic_bytes.restype = C.c_uint64
lib.rattle_cal_efficiency_permille.argtypes = [C.c_uint64, C.c_uint64]
lib.rattle_cal_efficiency_permille.restype = C.c_uint64
lib.rattle_predict_calibrated_rss.argtypes = [C.c_uint64, C.c_uint64, C.c_uint64]
lib.rattle_predict_calibrated_rss.restype = C.c_uint64
lib.rattle_profile_fresh.argtypes = [C.c_uint64] * 6
lib.rattle_profile_fresh.restype = C.c_uint64
lib.rattle_unified_eligible.argtypes = [C.c_uint64] * 7
lib.rattle_unified_eligible.restype = C.c_uint64
lib.rattle_unified_select4.argtypes = [C.c_uint64] * 12
lib.rattle_unified_select4.restype = C.c_uint64


def host_fingerprint_u64():
    raw = f"{platform.machine()}|{platform.processor()}|{platform.node()}|librattle_lowmem_opt.so"
    h = int(hashlib.sha256(raw.encode()).hexdigest()[:14], 16)
    return max(1, h)


class RattleLowMemOptimizer:
    def __init__(self, params, kind, lr, wd=0.01):
        self.params = [p for p in params if p.requires_grad]
        self.kind = kind  # 'adamw_fp32', 'lion_fp32', 'adamw_q8', 'factored_nomom'
        self.lr = float(lr)
        self.wd = float(wd)
        self.step_num = 0
        self.state = []
        for p in self.params:
            n = p.numel()
            if kind == "adamw_fp32":
                self.state.append((torch.zeros_like(p), torch.zeros_like(p)))
            elif kind == "lion_fp32":
                self.state.append((torch.zeros_like(p),))
            elif kind == "adamw_q8":
                nb = (n + 255) // 256
                self.state.append((
                    torch.zeros(n, dtype=torch.int8),
                    torch.zeros(n, dtype=torch.uint8),
                    torch.zeros(nb, dtype=torch.float32),
                    torch.zeros(nb, dtype=torch.float32),
                ))
            elif kind == "factored_nomom":
                if p.ndim == 2 and p.shape[0] >= 3 and p.shape[1] >= 3:
                    self.state.append(("2d", torch.zeros(p.shape[0], dtype=torch.float32), torch.zeros(p.shape[1], dtype=torch.float32)))
                else:
                    self.state.append(("1d", torch.zeros_like(p), torch.zeros_like(p)))
            else:
                raise ValueError(kind)

    def state_bytes(self):
        total = 0
        for st in self.state:
            for item in st:
                if isinstance(item, torch.Tensor):
                    total += item.numel() * item.element_size()
        return total

    def zero_grad(self):
        for p in self.params:
            p.grad = None

    @torch.no_grad()
    def step(self):
        self.step_num += 1
        if self.kind == "adamw_fp32":
            bc1 = 1.0 / (1.0 - 0.9 ** self.step_num)
            bc2 = 1.0 / math.sqrt(1.0 - 0.999 ** self.step_num)
            for p, (m, v) in zip(self.params, self.state):
                if p.grad is None:
                    continue
                g = p.grad.contiguous()
                n = p.numel()
                assert lib.rattle_adamw_fp32_step(p.data_ptr(), g.data_ptr(), m.data_ptr(), v.data_ptr(), n, self.lr, 0.9, 0.999, 1e-8, self.wd, bc1, bc2) == n
        elif self.kind == "lion_fp32":
            for p, (m,) in zip(self.params, self.state):
                if p.grad is None:
                    continue
                g = p.grad.contiguous()
                n = p.numel()
                assert lib.rattle_lion_fp32_step(p.data_ptr(), g.data_ptr(), m.data_ptr(), n, self.lr, 0.9, 0.99, self.wd) == n
        elif self.kind == "adamw_q8":
            bc1 = 1.0 / (1.0 - 0.9 ** self.step_num)
            bc2 = 1.0 / math.sqrt(1.0 - 0.999 ** self.step_num)
            for p, (mq, vq, sm, sv) in zip(self.params, self.state):
                if p.grad is None:
                    continue
                g = p.grad.contiguous()
                n = p.numel()
                assert lib.rattle_adamw_q8_step(p.data_ptr(), g.data_ptr(), mq.data_ptr(), vq.data_ptr(), sm.data_ptr(), sv.data_ptr(), n, self.lr, 0.9, 0.999, 1e-8, self.wd, bc1, bc2) == n
        elif self.kind == "factored_nomom":
            bc1 = 1.0 / (1.0 - 0.9 ** self.step_num)
            bc2 = 1.0 / math.sqrt(1.0 - 0.999 ** self.step_num)
            for p, st in zip(self.params, self.state):
                if p.grad is None:
                    continue
                g = p.grad.contiguous()
                if st[0] == "2d":
                    _, rv, cv = st
                    r, c = p.shape
                    assert lib.rattle_factored_nomom_2d_step(p.data_ptr(), g.data_ptr(), rv.data_ptr(), cv.data_ptr(), r, c, self.lr, 0.999, 1e-8, self.wd, bc2) == r * c
                else:
                    _, m, v = st
                    n = p.numel()
                    assert lib.rattle_adamw_fp32_step(p.data_ptr(), g.data_ptr(), m.data_ptr(), v.data_ptr(), n, self.lr, 0.9, 0.999, 1e-8, self.wd, bc1, bc2) == n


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


class ScaledTransformerLM(nn.Module):
    def __init__(self, d=128, n_layers=3, n_heads=4, seq_len=64):
        super().__init__()
        self.tok = nn.Embedding(256, d)
        self.pos = nn.Embedding(seq_len, d)
        nn.init.normal_(self.tok.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.pos.weight, mean=0.0, std=0.02)
        self.blocks = nn.ModuleList([TransformerBlock(d, n_heads) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, 256, bias=False)
        self.head.weight = self.tok.weight

    def forward(self, idx):
        B, T = idx.shape
        x = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))
        for b in self.blocks:
            x = b(x)
        return self.head(self.ln_f(x))


class DyadicBlock(nn.Module):
    OFFSETS = (1, 2, 4, 8, 16, 32)

    def __init__(self, d):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.loc = nn.Linear(d, d, bias=False)
        self.val = nn.Linear(d, d, bias=False)
        self.gate = nn.Linear(d, d)
        self.out = nn.Linear(d, d, bias=False)
        self.ln2 = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, 4 * d)
        self.fc2 = nn.Linear(4 * d, d)

    def forward(self, x):
        B, T, D = x.shape
        h = self.ln1(x)
        local = self.loc(h)
        v = self.val(h)
        acc = torch.zeros_like(v)
        cnt = torch.zeros((1, T, 1), dtype=v.dtype, device=v.device)
        for off in self.OFFSETS:
            if off < T:
                acc[:, off:, :] = acc[:, off:, :] + v[:, :-off, :]
                cnt[:, off:, :] = cnt[:, off:, :] + 1.0
        far = acc / cnt.clamp(min=1.0)
        g = torch.sigmoid(self.gate(h))
        mixed = local * (1.0 - g) + far * g
        x = x + self.out(mixed)
        x = x + self.fc2(F.gelu(self.fc1(self.ln2(x))))
        return x


class ScaledDyadicLM(nn.Module):
    def __init__(self, d=128, n_layers=3, seq_len=64):
        super().__init__()
        self.tok = nn.Embedding(256, d)
        self.pos = nn.Embedding(seq_len, d)
        nn.init.normal_(self.tok.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.pos.weight, mean=0.0, std=0.02)
        self.blocks = nn.ModuleList([DyadicBlock(d) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, 256, bias=False)
        self.head.weight = self.tok.weight

    def forward(self, idx):
        B, T = idx.shape
        x = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))
        for b in self.blocks:
            x = b(x)
        return self.head(self.ln_f(x))


def load_data(seq_len=64):
    tr_raw = TRAIN_FILE.read_bytes()
    ho_raw = HELDOUT_FILE.read_bytes()
    tr = torch.tensor(list(tr_raw), dtype=torch.long)
    ho = torch.tensor(list(ho_raw), dtype=torch.long)
    n_tr = (len(tr) - 1) // seq_len
    tr_x = torch.stack([tr[i * seq_len : i * seq_len + seq_len] for i in range(n_tr)])
    tr_y = torch.stack([tr[i * seq_len + 1 : i * seq_len + seq_len + 1] for i in range(n_tr)])
    n_ho = (len(ho) - 1) // seq_len
    ho_x = torch.stack([ho[i * seq_len : i * seq_len + seq_len] for i in range(n_ho)])
    ho_y = torch.stack([ho[i * seq_len + 1 : i * seq_len + seq_len + 1] for i in range(n_ho)])
    return tr_x, tr_y, ho_x, ho_y, {
        "train_bytes": len(tr_raw), "train_sha256": hashlib.sha256(tr_raw).hexdigest(),
        "heldout_bytes": len(ho_raw), "heldout_sha256": hashlib.sha256(ho_raw).hexdigest(),
    }


@torch.no_grad()
def eval_bpb(model, ho_x, ho_y):
    model.eval()
    loss = F.cross_entropy(model(ho_x).reshape(-1, 256), ho_y.reshape(-1)).item()
    model.train()
    return loss / math.log(2.0)


def make_model(arch, seed):
    torch.manual_seed(seed)
    return ScaledTransformerLM() if arch == "transformer" else ScaledDyadicLM()


def train_wall(arch, kind, lr, seed, tr_x, tr_y, ho_x, ho_y, budget_s=4.5, batch_size=16):
    model = make_model(arch, seed)
    n_params = sum(p.numel() for p in model.parameters())
    wd = 0.05 if kind == "lion_fp32" else 0.01
    opt = RattleLowMemOptimizer(model.parameters(), kind=kind, lr=lr, wd=wd)
    rng = torch.Generator().manual_seed(seed * 1000 + 13)
    n_tr = tr_x.shape[0]
    init_bpb = eval_bpb(model, ho_x, ho_y)
    steps = 0
    tokens = 0
    opt_s = 0.0
    t0 = time.perf_counter()
    while (time.perf_counter() - t0) < budget_s:
        idx = torch.randint(0, n_tr, (batch_size,), generator=rng)
        opt.zero_grad()
        loss = F.cross_entropy(model(tr_x[idx]).reshape(-1, 256), tr_y[idx].reshape(-1))
        loss.backward()
        to0 = time.perf_counter()
        opt.step()
        opt_s += time.perf_counter() - to0
        steps += 1
        tokens += batch_size * tr_x.shape[1]
    wall_s = time.perf_counter() - t0
    final_bpb = eval_bpb(model, ho_x, ho_y)
    finite = math.isfinite(final_bpb) and all(torch.isfinite(p).all().item() for p in model.parameters())
    return {
        "arch": arch, "kind": kind, "lr": lr, "seed": seed,
        "n_params": n_params, "state_bytes": opt.state_bytes(),
        "state_pct_of_adamw": round(100.0 * opt.state_bytes() / (8.0 * n_params), 2),
        "init_bpb": round(init_bpb, 5),
        "final_bpb": round(final_bpb, 5) if finite else None,
        "steps": steps, "tokens_per_sec": round(tokens / max(wall_s, 1e-6), 1),
        "train_wall_s": round(wall_s, 4),
        "opt_ms": round(opt_s * 1000.0, 3),
        "opt_share_pct": round(100.0 * opt_s / max(wall_s, 1e-6), 2),
        "all_finite": finite,
    }


CAL_WORKER = """
import ctypes as C, json, math, pathlib, statistics, sys, time
kind = sys.argv[1]
R = int(sys.argv[2]); COLS = int(sys.argv[3])
N = R * COLS
lib = C.CDLL(str(pathlib.Path(sys.argv[4])))
lib.rattle_adamw_fp32_step.argtypes = [C.c_void_p]*4 + [C.c_uint64] + [C.c_float]*7
lib.rattle_adamw_fp32_step.restype = C.c_uint64
lib.rattle_lion_fp32_step.argtypes = [C.c_void_p]*3 + [C.c_uint64] + [C.c_float]*4
lib.rattle_lion_fp32_step.restype = C.c_uint64
lib.rattle_adamw_q8_step.argtypes = [C.c_void_p]*6 + [C.c_uint64] + [C.c_float]*7
lib.rattle_adamw_q8_step.restype = C.c_uint64
lib.rattle_factored_nomom_2d_step.argtypes = [C.c_void_p]*4 + [C.c_uint64]*2 + [C.c_float]*5
lib.rattle_factored_nomom_2d_step.restype = C.c_uint64

def vmhwm():
    for line in open("/proc/self/status"):
        if line.startswith("VmHWM:"): return int(line.split()[1]) * 1024
    return 0

libc = C.CDLL("libc.so.6")
libc.calloc.argtypes = [C.c_size_t, C.c_size_t]; libc.calloc.restype = C.c_void_p
w = libc.calloc(N, 4); g = libc.calloc(N, 4)
C.memset(w, 0x3f, N * 4); C.memset(g, 0x3c, N * 4)

if kind == "adamw_fp32":
    m = libc.calloc(N, 4); v = libc.calloc(N, 4)
    C.memset(m, 0, N * 4); C.memset(v, 0, N * 4)
    fn = lambda: lib.rattle_adamw_fp32_step(w, g, m, v, N, 1e-3, 0.9, 0.999, 1e-8, 0.01, 10.0, 31.622776)
elif kind == "lion_fp32":
    m = libc.calloc(N, 4); C.memset(m, 0, N * 4)
    fn = lambda: lib.rattle_lion_fp32_step(w, g, m, N, 3e-4, 0.9, 0.99, 0.05)
elif kind == "adamw_q8":
    nb = (N + 255) // 256
    mq = libc.calloc(N, 1); vq = libc.calloc(N, 1); sm = libc.calloc(nb, 4); sv = libc.calloc(nb, 4)
    C.memset(mq, 0, N); C.memset(vq, 0, N); C.memset(sm, 0, nb * 4); C.memset(sv, 0, nb * 4)
    fn = lambda: lib.rattle_adamw_q8_step(w, g, mq, vq, sm, sv, N, 1e-3, 0.9, 0.999, 1e-8, 0.01, 10.0, 31.622776)
elif kind == "factored_nomom":
    rv = libc.calloc(R, 4); cv = libc.calloc(COLS, 4)
    C.memset(rv, 0, R * 4); C.memset(cv, 0, COLS * 4)
    fn = lambda: lib.rattle_factored_nomom_2d_step(w, g, rv, cv, R, COLS, 1e-3, 0.999, 1e-8, 0.01, 31.622776)

# Run 5 real timed trials to capture steady-state latency and true physical Peak RSS
ts = []
for _ in range(5):
    t0 = time.perf_counter()
    assert fn() == N
    ts.append((time.perf_counter() - t0) * 1000.0)
print(json.dumps({"kind": kind, "n": N, "trials": 5, "peak_rss_bytes": vmhwm(), "median_step_ms": round(statistics.median(ts), 3)}))
"""


def run_empirical_calibration():
    R, COLS = 4096, 4096
    N = R * COLS  # 16,777,216 params (64 MiB FP32 weights)
    theo_state = {
        "adamw_fp32": int(lib.rattle_adamw_fp32_state(N)),
        "lion_fp32": int(lib.rattle_lion_fp32_state(N)),
        "adamw_q8": int(lib.rattle_adamw_q8_state(N, 256)),
        "factored_nomom": int(lib.rattle_factored_2d_v_state(R, COLS)),
    }
    theo_traffic = {
        "adamw_fp32": int(lib.rattle_theo_traffic_bytes(1, N)),
        "lion_fp32": int(lib.rattle_theo_traffic_bytes(2, N)),
        "adamw_q8": int(lib.rattle_theo_traffic_bytes(3, N)),
        "factored_nomom": int(lib.rattle_theo_traffic_bytes(4, N)),
    }

    meas = {}
    for kind in ("adamw_fp32", "lion_fp32", "adamw_q8", "factored_nomom"):
        out = subprocess.check_output(
            [sys.executable, "-c", CAL_WORKER, kind, str(R), str(COLS), str(ROOT / "librattle_lowmem_opt.so")],
            text=True, timeout=60,
        ).strip()
        meas[kind] = json.loads(out)

    # Compare fixed proved theoretical savings vs empirically measured physical RSS & step latency!
    base_rss = meas["adamw_fp32"]["peak_rss_bytes"]
    base_state = theo_state["adamw_fp32"]
    base_ms = meas["adamw_fp32"]["median_step_ms"]
    # Estimate runtime base RSS (weights + grads + Python/C overhead without optimizer state)
    runtime_base_rss = meas["factored_nomom"]["peak_rss_bytes"] - theo_state["factored_nomom"]

    calibrated = {}
    for kind in ("adamw_fp32", "lion_fp32", "adamw_q8", "factored_nomom"):
        ts = theo_state[kind]
        theo_saved = base_state - ts
        meas_saved = max(0, base_rss - meas[kind]["peak_rss_bytes"])
        eff_permille = int(lib.rattle_cal_efficiency_permille(theo_saved, meas_saved)) if theo_saved > 0 else 1000
        # Calibrate state RSS multiplier (permille >= 1000) from empirical observation
        obs_state_rss = max(ts, meas[kind]["peak_rss_bytes"] - runtime_base_rss)
        scale_pm = 1000 if ts == 0 else min(2000, max(1000, (obs_state_rss * 1000 + ts - 1) // ts))
        pred_rss = int(lib.rattle_predict_calibrated_rss(runtime_base_rss, ts, scale_pm))

        theo_bw_speedup = round(theo_traffic["adamw_fp32"] / theo_traffic[kind], 3)
        meas_speedup = round(base_ms / meas[kind]["median_step_ms"], 3)

        calibrated[kind] = {
            "n": N, "shape": [R, COLS], "trials": meas[kind]["trials"],
            "proved_theo_state_bytes": ts,
            "proved_theo_state_mib": round(ts / (1024 * 1024), 3),
            "proved_theo_saved_bytes": theo_saved,
            "proved_theo_saved_mib": round(theo_saved / (1024 * 1024), 3),
            "measured_peak_rss_bytes": meas[kind]["peak_rss_bytes"],
            "measured_peak_rss_mib": round(meas[kind]["peak_rss_bytes"] / (1024 * 1024), 2),
            "measured_saved_rss_bytes": meas_saved,
            "measured_saved_rss_mib": round(meas_saved / (1024 * 1024), 2),
            "rattle_rss_savings_realization_permille": eff_permille,
            "calibrated_rss_scale_permille": int(scale_pm),
            "rattle_predicted_calibrated_rss_mib": round(pred_rss / (1024 * 1024), 2),
            "proved_theo_traffic_bytes": theo_traffic[kind],
            "theo_bw_speedup_vs_adamw_x": theo_bw_speedup,
            "measured_step_ms": meas[kind]["median_step_ms"],
            "measured_speedup_vs_adamw_x": meas_speedup,
            "speedup_realization_pct": round(100.0 * meas_speedup / theo_bw_speedup, 1),
        }

    hw_fp = host_fingerprint_u64()
    fresh_checks = {
        "hw_fingerprint_u64": hw_fp,
        "fresh_same_hw_same_n_5trials": bool(lib.rattle_profile_fresh(hw_fp, hw_fp, N, N, 5, 3)),
        "reject_changed_hw_fingerprint": not bool(lib.rattle_profile_fresh(hw_fp + 1, hw_fp, N, N, 5, 3)),
        "reject_changed_model_size": not bool(lib.rattle_profile_fresh(hw_fp, hw_fp, N * 2, N, 5, 3)),
        "reject_insufficient_trials": not bool(lib.rattle_profile_fresh(hw_fp, hw_fp, N, N, 2, 3)),
    }
    assert all(v is True for k, v in fresh_checks.items() if k != "hw_fingerprint_u64")
    return {"calibrated_16m": calibrated, "freshness_gate": fresh_checks}


def main():
    tr_x, tr_y, ho_x, ho_y, data_meta = load_data(seq_len=64)
    print("Dataset:", data_meta, flush=True)

    # 1. Empirical Hardware Calibration (theoretical vs real Linux Peak RSS & step latency at 16.78M params)
    cal = run_empirical_calibration()
    print("CALIBRATION_16M:", json.dumps(cal, indent=2), flush=True)

    # 2. Fair LR pilot sweep on scaled ~630K-param Transformer & Dyadic LMs (1.5s pilot, seed 11)
    lr_grids = {
        "adamw_fp32":     [1e-3, 3e-3, 6e-3],
        "lion_fp32":      [3e-4, 1e-3, 3e-3],
        "adamw_q8":       [1e-3, 3e-3, 6e-3],
        "factored_nomom": [1e-3, 3e-3, 6e-3],
    }
    best_lrs = {}
    sweep = {}
    for arch in ("transformer", "dyadic"):
        best_lrs[arch] = {}
        sweep[arch] = {}
        for kind, grid in lr_grids.items():
            best_bpb = 1e9
            best_lr = grid[0]
            sweep[arch][kind] = []
            for lr in grid:
                r = train_wall(arch, kind, lr, seed=11, tr_x=tr_x, tr_y=tr_y, ho_x=ho_x, ho_y=ho_y, budget_s=1.5)
                sweep[arch][kind].append({"lr": lr, "bpb": r["final_bpb"], "steps": r["steps"], "finite": r["all_finite"]})
                if r["all_finite"] and r["final_bpb"] < best_bpb:
                    best_bpb = r["final_bpb"]
                    best_lr = lr
            best_lrs[arch][kind] = best_lr
            print(f"Pilot [{arch}/{kind}]: best lr={best_lr} -> {best_bpb:.4f} bpb", flush=True)

    # 3. Matched 3-seed 4.5s wall-clock convergence runs on ~630K-param models
    seeds = [11, 22, 33]
    summary = {"transformer": {}, "dyadic": {}}
    raw_runs = {"transformer": {}, "dyadic": {}}
    for arch in ("transformer", "dyadic"):
        for kind in ("adamw_fp32", "lion_fp32", "adamw_q8", "factored_nomom"):
            lr = best_lrs[arch][kind]
            rows = [train_wall(arch, kind, lr, seed=s, tr_x=tr_x, tr_y=tr_y, ho_x=ho_x, ho_y=ho_y, budget_s=4.5) for s in seeds]
            raw_runs[arch][kind] = rows
            bpbs = [r["final_bpb"] for r in rows]
            summary[arch][kind] = {
                "lr": lr,
                "n_params": rows[0]["n_params"],
                "state_bytes": rows[0]["state_bytes"],
                "state_pct_of_adamw": rows[0]["state_pct_of_adamw"],
                "mean_init_bpb": round(statistics.mean(r["init_bpb"] for r in rows), 5),
                "mean_final_bpb": round(statistics.mean(bpbs), 5),
                "std_final_bpb": round(statistics.stdev(bpbs), 5),
                "mean_steps": round(statistics.mean(r["steps"] for r in rows), 1),
                "mean_tokens_per_sec": round(statistics.mean(r["tokens_per_sec"] for r in rows), 1),
                "mean_opt_ms": round(statistics.mean(r["opt_ms"] for r in rows), 3),
                "mean_opt_share_pct": round(statistics.mean(r["opt_share_pct"] for r in rows), 2),
                "all_finite": all(r["all_finite"] for r in rows),
            }
            print(
                f"SCALED_SUMMARY [{arch}/{kind}] ({rows[0]['n_params']} params, state={rows[0]['state_pct_of_adamw']}% of AdamW): "
                f"bpb={summary[arch][kind]['mean_final_bpb']} (+-{summary[arch][kind]['std_final_bpb']}) "
                f"steps={summary[arch][kind]['mean_steps']} opt_share={summary[arch][kind]['mean_opt_share_pct']}%",
                flush=True,
            )

    # 4. Unified Hardware-Aware Rattle Selector driven by live calibrated RSS + scaled Transformer convergence!
    reserve = 16 * 1024 * 1024
    cands = [
        (1, "adamw_fp32",     summary["transformer"]["adamw_fp32"]["mean_final_bpb"],     cal["calibrated_16m"]["adamw_fp32"]["measured_peak_rss_bytes"]),
        (2, "lion_fp32",      summary["transformer"]["lion_fp32"]["mean_final_bpb"],      cal["calibrated_16m"]["lion_fp32"]["measured_peak_rss_bytes"]),
        (3, "adamw_q8",       summary["transformer"]["adamw_q8"]["mean_final_bpb"],       cal["calibrated_16m"]["adamw_q8"]["measured_peak_rss_bytes"]),
        (4, "factored_nomom", summary["transformer"]["factored_nomom"]["mean_final_bpb"], cal["calibrated_16m"]["factored_nomom"]["measured_peak_rss_bytes"]),
    ]
    id2name = {0: "none", 1: "adamw_fp32", 2: "lion_fp32", 3: "adamw_q8", 4: "factored_nomom"}
    selector_scenarios = []
    for label, budget_mib, fresh_flag in [
        ("oom_120MiB", 120, 1),
        ("ultra_tight_175MiB", 175, 1),
        ("tight_210MiB", 210, 1),
        ("medium_245MiB", 245, 1),
        ("generous_320MiB", 320, 1),
        ("stale_profile_320MiB", 320, 0),
    ]:
        budget_b = budget_mib * 1024 * 1024
        args = []
        elig = {}
        for cid, cname, bpb, peak_b in cands:
            mbpb = int(round(bpb * 1000))
            e = int(lib.rattle_unified_eligible(fresh_flag, 1, 1, mbpb, peak_b, budget_b, reserve))
            elig[cname] = bool(e)
            args.extend([e, mbpb, peak_b])
        win = int(lib.rattle_unified_select4(*args))
        selector_scenarios.append({
            "scenario": label, "budget_mib": budget_mib, "reserve_mib": 16, "profile_fresh": bool(fresh_flag),
            "eligible": elig, "selected_id": win, "selected_optimizer": id2name[win],
        })
    print("UNIFIED_SELECTOR:", json.dumps(selector_scenarios, indent=2), flush=True)

    profile = {
        "dataset": data_meta,
        "calibration": cal,
        "best_lrs": best_lrs,
        "pilot_sweep": sweep,
        "scaled_summary_3seed_4p5s": summary,
        "unified_selector_scenarios": selector_scenarios,
        "raw_runs": raw_runs,
    }
    (ROOT / "UNIFIED-CALIBRATION-AND-BENCH.json").write_text(json.dumps(profile, indent=2) + "\n")
    print("SAVED UNIFIED-CALIBRATION-AND-BENCH.json", flush=True)


if __name__ == "__main__":
    main()
