#!/usr/bin/env python3
"""
Matched multi-seed neural-network training benchmark driven by compiled Rattle native optimizers:
  1. Full-Batch GD         (rattle_sgd_step_f32, 0 state bytes)
  2. Mini-Batch SGD        (rattle_sgd_step_f32, 0 state bytes)
  3. Mini-Batch Momentum   (rattle_momentum_step_f32, 4*N state bytes)
  4. Mini-Batch AdamW      (rattle_adamw_step_f32, 8*N state bytes)
Evaluates convergence per wall-clock second on two parameter-matched architectures
(Causal Transformer LM and Gated Dyadic Convolution LM) using real frozen text bytes,
cross-checks end-to-end training parity against PyTorch torch.optim, measures isolated
physical Peak RSS at 16.78M parameters, and runs the formally proved Rattle hardware-aware
optimizer selector.
"""
import ctypes as C
import hashlib
import json
import math
import pathlib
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

rlib = C.CDLL(str(ROOT / "librattle_nn_opt.so"))
rlib.rattle_sgd_step_f32.argtypes = [C.c_void_p, C.c_void_p, C.c_uint64, C.c_float, C.c_float]
rlib.rattle_sgd_step_f32.restype = C.c_uint64
rlib.rattle_momentum_step_f32.argtypes = [C.c_void_p, C.c_void_p, C.c_void_p, C.c_uint64, C.c_float, C.c_float, C.c_float]
rlib.rattle_momentum_step_f32.restype = C.c_uint64
rlib.rattle_adamw_step_f32.argtypes = [C.c_void_p] * 4 + [C.c_uint64] + [C.c_float] * 7
rlib.rattle_adamw_step_f32.restype = C.c_uint64
rlib.rattle_opt_state_bytes.argtypes = [C.c_uint64, C.c_uint64, C.c_uint64]
rlib.rattle_opt_state_bytes.restype = C.c_uint64
rlib.rattle_opt_total_working_bytes.argtypes = [C.c_uint64] * 5
rlib.rattle_opt_total_working_bytes.restype = C.c_uint64
rlib.rattle_opt_eligible.argtypes = [C.c_uint64] * 8
rlib.rattle_opt_eligible.restype = C.c_uint64
rlib.rattle_opt_select4.argtypes = [C.c_uint64] * 12
rlib.rattle_opt_select4.restype = C.c_uint64


class RattleOptimizer:
    """Thin Python driver delegating all parameter updates to compiled librattle_nn_opt.so."""

    def __init__(self, params, kind, lr, beta1=0.9, beta2=0.999, eps=1e-8, wd=0.0):
        self.params = [p for p in params if p.requires_grad]
        self.kind = kind
        self.lr = float(lr)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.eps = float(eps)
        self.wd = float(wd)
        self.step_num = 0
        self.m = [torch.zeros_like(p) for p in self.params] if kind in ("momentum", "adamw") else None
        self.v = [torch.zeros_like(p) for p in self.params] if kind == "adamw" else None

    def state_bytes(self):
        total = 0
        if self.m is not None:
            total += sum(t.numel() * t.element_size() for t in self.m)
        if self.v is not None:
            total += sum(t.numel() * t.element_size() for t in self.v)
        return total

    @torch.no_grad()
    def step(self):
        self.step_num += 1
        if self.kind == "sgd":
            for p in self.params:
                if p.grad is None:
                    continue
                g = p.grad.contiguous()
                n = p.numel()
                rc = rlib.rattle_sgd_step_f32(p.data_ptr(), g.data_ptr(), n, self.lr, self.wd)
                assert rc == n
        elif self.kind == "momentum":
            for p, v in zip(self.params, self.m):
                if p.grad is None:
                    continue
                g = p.grad.contiguous()
                n = p.numel()
                rc = rlib.rattle_momentum_step_f32(p.data_ptr(), g.data_ptr(), v.data_ptr(), n, self.lr, self.beta1, self.wd)
                assert rc == n
        elif self.kind == "adamw":
            bc1_inv = 1.0 / (1.0 - self.beta1 ** self.step_num)
            bc2_sqrt_inv = 1.0 / math.sqrt(1.0 - self.beta2 ** self.step_num)
            for p, m, v in zip(self.params, self.m, self.v):
                if p.grad is None:
                    continue
                g = p.grad.contiguous()
                n = p.numel()
                rc = rlib.rattle_adamw_step_f32(
                    p.data_ptr(), g.data_ptr(), m.data_ptr(), v.data_ptr(), n,
                    self.lr, self.beta1, self.beta2, self.eps, self.wd, bc1_inv, bc2_sqrt_inv,
                )
                assert rc == n
        else:
            raise ValueError(self.kind)

    def zero_grad(self):
        for p in self.params:
            p.grad = None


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


class CausalTransformerLM(nn.Module):
    def __init__(self, d=64, n_layers=2, n_heads=4, seq_len=64):
        super().__init__()
        self.tok = nn.Embedding(256, d)
        self.pos = nn.Embedding(seq_len, d)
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


class GatedDyadicLM(nn.Module):
    def __init__(self, d=64, n_layers=2, seq_len=64):
        super().__init__()
        self.tok = nn.Embedding(256, d)
        self.pos = nn.Embedding(seq_len, d)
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
    meta = {
        "train_file": str(TRAIN_FILE),
        "train_bytes": len(tr_raw),
        "train_sha256": hashlib.sha256(tr_raw).hexdigest(),
        "heldout_file": str(HELDOUT_FILE),
        "heldout_bytes": len(ho_raw),
        "heldout_sha256": hashlib.sha256(ho_raw).hexdigest(),
        "train_seqs": int(n_tr),
        "heldout_seqs": int(n_ho),
        "seq_len": seq_len,
    }
    return tr_x, tr_y, ho_x, ho_y, meta


@torch.no_grad()
def eval_bpb(model, ho_x, ho_y):
    model.eval()
    logits = model(ho_x)
    loss = F.cross_entropy(logits.reshape(-1, 256), ho_y.reshape(-1)).item()
    model.train()
    return loss / math.log(2.0)


def make_model(arch, seed):
    torch.manual_seed(seed)
    if arch == "transformer":
        return CausalTransformerLM(d=64, n_layers=2, n_heads=4, seq_len=64)
    if arch == "dyadic":
        return GatedDyadicLM(d=64, n_layers=2, seq_len=64)
    raise ValueError(arch)


def train_wall_budget(arch, opt_name, lr, seed, tr_x, tr_y, ho_x, ho_y, budget_s=4.0, batch_size=32, checkpoints=(1.0, 2.0, 4.0)):
    model = make_model(arch, seed)
    n_params = sum(p.numel() for p in model.parameters())
    kind = "sgd" if opt_name in ("full_batch_gd", "sgd") else opt_name
    wd = 0.01 if opt_name == "adamw" else 0.0
    opt = RattleOptimizer(model.parameters(), kind=kind, lr=lr, beta1=0.9, beta2=0.999, eps=1e-8, wd=wd)

    rng = torch.Generator().manual_seed(seed * 1000 + 7)
    n_tr = tr_x.shape[0]
    fb_n = min(n_tr, 512)
    fb_chunks = fb_n // 64

    init_bpb = eval_bpb(model, ho_x, ho_y)
    curve = []
    next_cp = 0
    steps = 0
    tokens_seen = 0
    opt_time_s = 0.0
    t_start = time.perf_counter()
    eval_pause_s = 0.0
    diverged = False

    while True:
        elapsed = (time.perf_counter() - t_start) - eval_pause_s
        if elapsed >= budget_s:
            break
        opt.zero_grad()
        if opt_name == "full_batch_gd":
            for c in range(fb_chunks):
                xb = tr_x[c * 64 : (c + 1) * 64]
                yb = tr_y[c * 64 : (c + 1) * 64]
                loss = F.cross_entropy(model(xb).reshape(-1, 256), yb.reshape(-1)) / fb_chunks
                loss.backward()
            tokens_seen += fb_n * tr_x.shape[1]
        else:
            idx = torch.randint(0, n_tr, (batch_size,), generator=rng)
            xb = tr_x[idx]
            yb = tr_y[idx]
            loss = F.cross_entropy(model(xb).reshape(-1, 256), yb.reshape(-1))
            loss.backward()
            tokens_seen += batch_size * tr_x.shape[1]

        t_o0 = time.perf_counter()
        opt.step()
        opt_time_s += time.perf_counter() - t_o0
        steps += 1

        elapsed = (time.perf_counter() - t_start) - eval_pause_s
        while next_cp < len(checkpoints) and elapsed >= checkpoints[next_cp]:
            te0 = time.perf_counter()
            bpb = eval_bpb(model, ho_x, ho_y)
            eval_pause_s += time.perf_counter() - te0
            if not math.isfinite(bpb):
                diverged = True
                break
            curve.append({"target_s": checkpoints[next_cp], "elapsed_s": round(elapsed, 3), "steps": steps, "heldout_bpb": round(bpb, 5)})
            next_cp += 1
        if diverged:
            break

    te0 = time.perf_counter()
    final_bpb = eval_bpb(model, ho_x, ho_y)
    eval_pause_s += time.perf_counter() - te0
    total_train_s = (time.perf_counter() - t_start) - eval_pause_s
    all_finite = math.isfinite(final_bpb) and all(torch.isfinite(p).all().item() for p in model.parameters())

    return {
        "arch": arch, "optimizer": opt_name, "lr": lr, "seed": seed,
        "n_params": n_params,
        "state_bytes": opt.state_bytes(),
        "init_bpb": round(init_bpb, 5),
        "final_bpb": round(final_bpb, 5) if all_finite else None,
        "bpb_gain": round(init_bpb - final_bpb, 5) if all_finite else None,
        "bpb_gain_per_sec": round((init_bpb - final_bpb) / max(total_train_s, 1e-6), 5) if all_finite else None,
        "steps": steps,
        "tokens_seen": tokens_seen,
        "tokens_per_sec": round(tokens_seen / max(total_train_s, 1e-6), 1),
        "train_wall_s": round(total_train_s, 4),
        "opt_wall_ms": round(opt_time_s * 1000.0, 3),
        "opt_share_pct": round(100.0 * opt_time_s / max(total_train_s, 1e-6), 2),
        "all_finite": all_finite,
        "curve": curve,
    }


def check_end_to_end_torch_parity(tr_x, tr_y, ho_x, ho_y):
    out = {}
    for name, lr, kind in [("sgd", 0.1, "sgd"), ("momentum", 0.05, "momentum"), ("adamw", 3e-3, "adamw")]:
        m_r = make_model("transformer", 11)
        m_t = make_model("transformer", 11)
        opt_r = RattleOptimizer(m_r.parameters(), kind=kind, lr=lr, beta1=0.9, beta2=0.999, eps=1e-8, wd=(0.01 if kind == "adamw" else 0.0))
        if kind == "sgd":
            opt_t = torch.optim.SGD(m_t.parameters(), lr=lr, momentum=0.0, weight_decay=0.0)
        elif kind == "momentum":
            opt_t = torch.optim.SGD(m_t.parameters(), lr=lr, momentum=0.9, weight_decay=0.0)
        else:
            opt_t = torch.optim.AdamW(m_t.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)

        rng = torch.Generator().manual_seed(999)
        t_r_opt = 0.0
        t_t_opt = 0.0
        step1_max_diff = None
        for step_i in range(25):
            idx = torch.randint(0, tr_x.shape[0], (32,), generator=rng)
            xb = tr_x[idx]
            yb = tr_y[idx]
            opt_r.zero_grad()
            F.cross_entropy(m_r(xb).reshape(-1, 256), yb.reshape(-1)).backward()
            t0 = time.perf_counter()
            opt_r.step()
            t_r_opt += time.perf_counter() - t0

            opt_t.zero_grad()
            F.cross_entropy(m_t(xb).reshape(-1, 256), yb.reshape(-1)).backward()
            t0 = time.perf_counter()
            opt_t.step()
            t_t_opt += time.perf_counter() - t0
            if step_i == 0:
                step1_max_diff = max((a - b).abs().max().item() for a, b in zip(m_r.parameters(), m_t.parameters()))
                assert step1_max_diff < 1e-6, f"Step-1 parity drift {name}: {step1_max_diff}"

        bpb_r = eval_bpb(m_r, ho_x, ho_y)
        bpb_t = eval_bpb(m_t, ho_x, ho_y)
        max_w_diff = max((a - b).abs().max().item() for a, b in zip(m_r.parameters(), m_t.parameters()))
        assert abs(bpb_r - bpb_t) < 5e-3, f"25-step parity drift {name}: {bpb_r} vs {bpb_t}"
        out[name] = {
            "steps": 25,
            "step1_max_param_abs_diff": float(step1_max_diff),
            "rattle_heldout_bpb": round(bpb_r, 6),
            "torch_heldout_bpb": round(bpb_t, 6),
            "bpb_abs_diff": round(abs(bpb_r - bpb_t), 8),
            "step25_max_param_abs_diff": float(max_w_diff),
            "rattle_opt_ms": round(t_r_opt * 1000.0, 3),
            "torch_opt_ms": round(t_t_opt * 1000.0, 3),
            "opt_speedup_x": round(t_t_opt / max(t_r_opt, 1e-9), 2),
        }
    return out


RSS_WORKER = """
import ctypes as C, json, pathlib, sys, time
mode = sys.argv[1]
N = int(sys.argv[2])
lib = C.CDLL(str(pathlib.Path(sys.argv[3])))
lib.rattle_sgd_step_f32.argtypes = [C.c_void_p, C.c_void_p, C.c_uint64, C.c_float, C.c_float]
lib.rattle_sgd_step_f32.restype = C.c_uint64
lib.rattle_momentum_step_f32.argtypes = [C.c_void_p, C.c_void_p, C.c_void_p, C.c_uint64, C.c_float, C.c_float, C.c_float]
lib.rattle_momentum_step_f32.restype = C.c_uint64
lib.rattle_adamw_step_f32.argtypes = [C.c_void_p]*4 + [C.c_uint64] + [C.c_float]*7
lib.rattle_adamw_step_f32.restype = C.c_uint64
def vmhwm_bytes():
    for line in open("/proc/self/status"):
        if line.startswith("VmHWM:"):
            return int(line.split()[1]) * 1024
    return 0
libc = C.CDLL("libc.so.6")
libc.calloc.argtypes = [C.c_size_t, C.c_size_t]
libc.calloc.restype = C.c_void_p
w = libc.calloc(N, 4); g = libc.calloc(N, 4)
C.memset(w, 0x3f, N * 4); C.memset(g, 0x3c, N * 4)
m = libc.calloc(N, 4) if mode in ("momentum", "adamw") else 0
v = libc.calloc(N, 4) if mode == "adamw" else 0
if m: C.memset(m, 0, N * 4)
if v: C.memset(v, 0, N * 4)
t0 = time.perf_counter()
if mode == "sgd":
    rc = lib.rattle_sgd_step_f32(w, g, N, 1e-3, 0.01)
elif mode == "momentum":
    rc = lib.rattle_momentum_step_f32(w, g, m, N, 1e-3, 0.9, 0.01)
else:
    rc = lib.rattle_adamw_step_f32(w, g, m, v, N, 1e-3, 0.9, 0.999, 1e-8, 0.01, 10.0, 31.622776)
dt_ms = (time.perf_counter() - t0) * 1000.0
assert rc == N
print(json.dumps({"mode": mode, "n": N, "peak_rss_bytes": vmhwm_bytes(), "step_ms": round(dt_ms, 3)}))
"""


def measure_physical_rss_scale():
    N = 16_777_216  # 64 MiB FP32 weights
    rows = {}
    for mode, mid in [("sgd", 1), ("momentum", 2), ("adamw", 3)]:
        out = subprocess.check_output(
            [sys.executable, "-c", RSS_WORKER, mode, str(N), str(ROOT / "librattle_nn_opt.so")],
            text=True, timeout=60,
        ).strip()
        row = json.loads(out)
        row["proved_state_bytes"] = int(rlib.rattle_opt_state_bytes(mid, N, 4))
        row["proved_working_bytes"] = int(rlib.rattle_opt_total_working_bytes(mid, N, 4, 4, 4))
        row["peak_rss_mib"] = round(row["peak_rss_bytes"] / (1024 * 1024), 2)
        rows[mode] = row
    return rows


def main():
    tr_x, tr_y, ho_x, ho_y, data_meta = load_data(seq_len=64)
    print("Loaded frozen corpus:", data_meta, flush=True)

    parity = check_end_to_end_torch_parity(tr_x, tr_y, ho_x, ho_y)
    print("End-to-end PyTorch parity OK:", json.dumps(parity), flush=True)

    lr_grids = {
        "full_batch_gd": [0.1, 0.5, 1.5, 3.0],
        "sgd":           [0.05, 0.2, 0.5, 1.0],
        "momentum":      [0.01, 0.05, 0.15, 0.3],
        "adamw":         [1e-3, 3e-3, 6e-3, 1e-2],
    }
    best_lrs = {}
    sweep_log = {}
    for arch in ("transformer", "dyadic"):
        best_lrs[arch] = {}
        sweep_log[arch] = {}
        for opt_name, grid in lr_grids.items():
            best_bpb = 1e9
            best_lr = grid[0]
            sweep_log[arch][opt_name] = []
            for lr in grid:
                r = train_wall_budget(arch, opt_name, lr, seed=11, tr_x=tr_x, tr_y=tr_y, ho_x=ho_x, ho_y=ho_y, budget_s=1.2, checkpoints=(1.2,))
                sweep_log[arch][opt_name].append({"lr": lr, "bpb": r["final_bpb"], "steps": r["steps"], "finite": r["all_finite"]})
                if r["all_finite"] and r["final_bpb"] < best_bpb:
                    best_bpb = r["final_bpb"]
                    best_lr = lr
            best_lrs[arch][opt_name] = best_lr
            print(f"Pilot best LR [{arch}/{opt_name}]: lr={best_lr} -> {best_bpb:.4f} bpb", flush=True)

    seeds = [11, 22, 33]
    runs = {"transformer": {}, "dyadic": {}}
    summary = {"transformer": {}, "dyadic": {}}
    for arch in ("transformer", "dyadic"):
        for opt_name in ("full_batch_gd", "sgd", "momentum", "adamw"):
            lr = best_lrs[arch][opt_name]
            seed_rows = []
            for s in seeds:
                r = train_wall_budget(arch, opt_name, lr, seed=s, tr_x=tr_x, tr_y=tr_y, ho_x=ho_x, ho_y=ho_y, budget_s=4.0, checkpoints=(1.0, 2.0, 4.0))
                seed_rows.append(r)
            runs[arch][opt_name] = seed_rows
            bpbs = [x["final_bpb"] for x in seed_rows]
            summary[arch][opt_name] = {
                "lr": lr,
                "n_params": seed_rows[0]["n_params"],
                "state_bytes": seed_rows[0]["state_bytes"],
                "mean_init_bpb": round(statistics.mean(x["init_bpb"] for x in seed_rows), 5),
                "mean_final_bpb": round(statistics.mean(bpbs), 5),
                "std_final_bpb": round(statistics.stdev(bpbs), 5),
                "mean_bpb_gain_per_sec": round(statistics.mean(x["bpb_gain_per_sec"] for x in seed_rows), 5),
                "mean_steps": round(statistics.mean(x["steps"] for x in seed_rows), 1),
                "mean_tokens_per_sec": round(statistics.mean(x["tokens_per_sec"] for x in seed_rows), 1),
                "mean_opt_ms": round(statistics.mean(x["opt_wall_ms"] for x in seed_rows), 3),
                "mean_opt_share_pct": round(statistics.mean(x["opt_share_pct"] for x in seed_rows), 2),
                "all_finite": all(x["all_finite"] for x in seed_rows),
            }
            print(
                f"SUMMARY [{arch}/{opt_name}]: bpb={summary[arch][opt_name]['mean_final_bpb']} "
                f"(+-{summary[arch][opt_name]['std_final_bpb']}) steps={summary[arch][opt_name]['mean_steps']} "
                f"tok/s={summary[arch][opt_name]['mean_tokens_per_sec']}",
                flush=True,
            )

    rss_scale = measure_physical_rss_scale()
    print("Isolated 16.78M-param Physical Peak RSS:", json.dumps(rss_scale), flush=True)

    reserve = 16 * 1024 * 1024
    cands = [
        (1, "full_batch_gd", summary["transformer"]["full_batch_gd"]["mean_final_bpb"], rss_scale["sgd"]["peak_rss_bytes"], rss_scale["sgd"]["proved_state_bytes"]),
        (2, "sgd",           summary["transformer"]["sgd"]["mean_final_bpb"],           rss_scale["sgd"]["peak_rss_bytes"], rss_scale["sgd"]["proved_state_bytes"]),
        (3, "momentum",      summary["transformer"]["momentum"]["mean_final_bpb"],      rss_scale["momentum"]["peak_rss_bytes"], rss_scale["momentum"]["proved_state_bytes"]),
        (4, "adamw",         summary["transformer"]["adamw"]["mean_final_bpb"],         rss_scale["adamw"]["peak_rss_bytes"], rss_scale["adamw"]["proved_state_bytes"]),
    ]
    id_to_name = {0: "none", 1: "full_batch_gd", 2: "sgd", 3: "momentum", 4: "adamw"}
    selector_scenarios = []
    for label, budget_mib in [("tight_170MiB", 170), ("medium_230MiB", 230), ("generous_320MiB", 320), ("oom_100MiB", 100)]:
        budget_b = budget_mib * 1024 * 1024
        args = []
        elig_map = {}
        for cid, cname, bpb, peak_b, st_b in cands:
            mbpb = int(round(bpb * 1000))
            e = int(rlib.rattle_opt_eligible(1, 1, mbpb, 4000, peak_b, st_b, budget_b, reserve))
            elig_map[cname] = bool(e)
            args.extend([e, mbpb, peak_b])
        winner_id = int(rlib.rattle_opt_select4(*args))
        selector_scenarios.append({
            "scenario": label, "budget_mib": budget_mib, "reserve_mib": 16,
            "eligible": elig_map, "selected_id": winner_id, "selected_optimizer": id_to_name[winner_id],
        })
    print("Rattle Selector Scenarios:", json.dumps(selector_scenarios, indent=2), flush=True)

    full_report = {
        "dataset": data_meta,
        "end_to_end_torch_parity": parity,
        "pilot_lr_sweep": sweep_log,
        "best_lrs": best_lrs,
        "summary_3seed_4s": summary,
        "physical_rss_16m_params": rss_scale,
        "rattle_hardware_selector": selector_scenarios,
        "raw_runs": runs,
    }
    (ROOT / "NEURAL-CONVERGENCE-BENCH.json").write_text(json.dumps(full_report, indent=2) + "\n")
    print("SAVED NEURAL-CONVERGENCE-BENCH.json", flush=True)


if __name__ == "__main__":
    main()
