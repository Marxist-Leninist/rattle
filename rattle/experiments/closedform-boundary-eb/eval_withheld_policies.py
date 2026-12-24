#!/usr/bin/env python3
"""Real withheld-model & withheld-data empirical test of Rattle's closed-form
Empirical-Bayes precision-weighted Shared vs Local vs Hybrid LR policy model.

- 3 Calibration model families on 3 disjoint real text corpora -> fit shared prior (mu0, p0)
  in BOTH raw log-LR space and dimensionless relative-update-scale log-rho space.
- 4 Unseen WITHHELD model families (Wide Transformer, Deep Gated Dyadic, 906B-style
  RMSNorm+ReLU^2+QK-Norm+RoPE Transformer, and Dual-Scale 906B Surrogate) on 4 DISJOINT
  real text corpora -> evaluate full-horizon withheld-test bits/byte across evidence
  budgets n_local in {0, 1, 2, 4, 8} using compiled native Rattle `rattle_eb_hybrid_f64`.
"""
import ctypes, glob, hashlib, json, math, os, pathlib, statistics, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---- Real disjoint file corpora from system sources ----
def load_disjoint_corpora():
    py_files = sorted(glob.glob("/usr/lib/python3.*/**/*.py", recursive=True))
    if len(py_files) < 80:
        py_files = sorted(glob.glob("/opt/conda/lib/python3.*/**/*.py", recursive=True))
    c_files = sorted(glob.glob("/usr/include/**/*.h", recursive=True))
    doc_files = sorted(
        glob.glob("/usr/share/doc/**/README*", recursive=True)
        + glob.glob("/usr/share/doc/**/copyright", recursive=True)
    )

    def read_slice(files, start, end, max_bytes=260000):
        buf = bytearray()
        for f in files[start:end]:
            try:
                data = pathlib.Path(f).read_bytes()
            except OSError:
                continue
            if not data or b"\x00" in data[:1024]:
                continue
            buf.extend(data)
            buf.append(10)
            if len(buf) >= max_bytes:
                break
        arr = np.frombuffer(bytes(buf[:max_bytes]), dtype=np.uint8).copy()
        assert len(arr) >= 65536, f"corpus too small: {len(arr)}"
        return arr

    # Strictly disjoint file index slices across all 7 corpora!
    half_py = len(py_files) // 2
    half_c = len(c_files) // 2
    third_doc = max(1, len(doc_files) // 3)
    corpora = {
        "cal_A_py1": read_slice(py_files, 0, half_py),
        "cal_B_c1": read_slice(c_files, 0, half_c),
        "cal_C_doc1": read_slice(doc_files, 0, third_doc),
        "held_D_py2": read_slice(py_files, half_py, len(py_files)),
        "held_E_c2": read_slice(c_files, half_c, len(c_files)),
        "held_F_doc2": read_slice(doc_files, third_doc, 2 * third_doc),
        "held_G_doc3": read_slice(doc_files, 2 * third_doc, len(doc_files)),
    }
    hashes = {k: {"bytes": int(len(v)), "sha256": hashlib.sha256(v.tobytes()).hexdigest()[:16]} for k, v in corpora.items()}
    return corpora, hashes

def split_corpus(arr):
    n = len(arr)
    t1 = int(n * 0.70)
    t2 = int(n * 0.85)
    return arr[:t1], arr[t1:t2], arr[t2:]

def sample_batch(arr, batch_size, seq_len, rng):
    max_start = len(arr) - seq_len - 2
    starts = rng.integers(0, max_start, size=batch_size)
    x = np.stack([arr[s : s + seq_len] for s in starts])
    y = np.stack([arr[s + 1 : s + 1 + seq_len] for s in starts])
    return torch.from_numpy(x.astype(np.int64)).to(DEVICE), torch.from_numpy(y.astype(np.int64)).to(DEVICE)

# ---- 4 Distinct Real Neural Architectures ----
class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.g = nn.Parameter(torch.ones(d))
        self.eps = eps
    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.g

class CausalAttentionBlock(nn.Module):
    def __init__(self, d, n_heads, ff, style="pre_ln", weight_scale=1.0):
        super().__init__()
        self.d = d
        self.nh = n_heads
        self.hd = d // n_heads
        self.style = style
        self.n1 = RMSNorm(d) if style == "906b" else nn.LayerNorm(d)
        self.n2 = RMSNorm(d) if style == "906b" else nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.up = nn.Linear(d, ff, bias=False)
        self.down = nn.Linear(ff, d, bias=False)
        if style == "906b":
            self.nh_mlp = RMSNorm(ff)
        if weight_scale != 1.0:
            with torch.no_grad():
                for m in (self.qkv, self.proj, self.up, self.down):
                    m.weight.mul_(weight_scale)

    def _apply_rope(self, x):
        # x: [B, H, T, hd]
        T, hd = x.shape[2], x.shape[3]
        half = hd // 2
        pos = torch.arange(T, device=x.device, dtype=x.dtype)
        inv = 1.0 / (10000.0 ** (torch.arange(0, half, device=x.device, dtype=x.dtype) / half))
        ang = torch.outer(pos, inv)[None, None, :, :]
        c, s = torch.cos(ang), torch.sin(ang)
        x1, x2 = x[..., :half], x[..., half:]
        return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)

    def forward(self, x):
        B, T, D = x.shape
        h = self.n1(x)
        qkv = self.qkv(h).view(B, T, 3, self.nh, self.hd).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        if self.style == "906b":
            q = self._apply_rope(F.normalize(q, dim=-1) * math.sqrt(self.hd))
            k = self._apply_rope(F.normalize(k, dim=-1))
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(attn.transpose(1, 2).contiguous().view(B, T, D))
        h2 = self.n2(x)
        if self.style == "906b":
            m = self.down(self.nh_mlp(F.relu(self.up(h2)).square()))
        else:
            m = self.down(F.gelu(self.up(h2)))
        return x + m

class GatedDyadicBlock(nn.Module):
    def __init__(self, d, offsets=(1, 2, 4, 8, 16, 32)):
        super().__init__()
        self.offsets = offsets
        self.n1 = RMSNorm(d)
        self.n2 = RMSNorm(d)
        self.gate = nn.Linear(d, d)
        self.mix_w = nn.Parameter(torch.randn(len(offsets), d) * 0.08)
        self.proj = nn.Linear(d, d, bias=False)
        self.up = nn.Linear(d, 3 * d, bias=False)
        self.down = nn.Linear(3 * d, d, bias=False)

    def forward(self, x):
        B, T, D = x.shape
        h = self.n1(x)
        acc = torch.zeros_like(h)
        for idx, off in enumerate(self.offsets):
            if off < T:
                shifted = F.pad(h[:, :-off, :], (0, 0, off, 0))
                acc = acc + shifted * self.mix_w[idx]
        g = torch.sigmoid(self.gate(h))
        x = x + self.proj(g * acc + (1.0 - g) * h)
        x = x + self.down(F.gelu(self.up(self.n2(x))))
        return x

class CausalConvMLPBlock(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.n1 = nn.LayerNorm(d)
        self.n2 = nn.LayerNorm(d)
        self.conv = nn.Conv1d(d, d, kernel_size=5, groups=d)
        self.pw = nn.Linear(d, d, bias=False)
        self.up = nn.Linear(d, 2 * d)
        self.down = nn.Linear(2 * d, d)

    def forward(self, x):
        h = self.n1(x).transpose(1, 2)
        h = F.pad(h, (4, 0))
        h = self.conv(h).transpose(1, 2)
        x = x + self.pw(h)
        return x + self.down(F.gelu(self.up(self.n2(x))))

class ByteLM(nn.Module):
    def __init__(self, arch, d, layers, seq_len=128, weight_scale=1.0):
        super().__init__()
        self.emb = nn.Embedding(256, d)
        self.pos = nn.Embedding(seq_len, d) if arch != "tf_906b" else None
        blocks = []
        for _ in range(layers):
            if arch == "tf":
                blocks.append(CausalAttentionBlock(d, max(2, d // 32), 4 * d, style="pre_ln", weight_scale=weight_scale))
            elif arch == "tf_906b":
                blocks.append(CausalAttentionBlock(d, max(2, d // 32), 4 * d, style="906b", weight_scale=weight_scale))
            elif arch == "dyadic":
                blocks.append(GatedDyadicBlock(d, offsets=(1, 2, 4, 8, 16, 32, 64)))
            elif arch == "convmixer":
                blocks.append(CausalConvMLPBlock(d))
            else:
                raise ValueError(arch)
        self.blocks = nn.ModuleList(blocks)
        self.norm = RMSNorm(d) if arch in ("tf_906b", "dyadic") else nn.LayerNorm(d)
        self.head = nn.Linear(d, 256, bias=False)
        if weight_scale != 1.0:
            with torch.no_grad():
                self.emb.weight.mul_(weight_scale)
                self.head.weight.mul_(weight_scale)

    def forward(self, x):
        B, T = x.shape
        h = self.emb(x)
        if self.pos is not None:
            h = h + self.pos(torch.arange(T, device=x.device)[None, :])
        for blk in self.blocks:
            h = blk(h)
        return self.head(self.norm(h))

def measure_init_scale(model_fn, train_arr, seq_len=128, batch_size=32, seed=101):
    """Measure median ||theta|| / ||g|| across 4 warmup mini-batches for dimensionless LR transfer."""
    torch.manual_seed(seed)
    m = model_fn().to(DEVICE)
    rng = np.random.default_rng(seed)
    ratios = []
    for _ in range(4):
        m.zero_grad(set_to_none=True)
        xb, yb = sample_batch(train_arr, batch_size, seq_len, rng)
        loss = F.cross_entropy(m(xb).view(-1, 256), yb.view(-1))
        loss.backward()
        p_norm = math.sqrt(sum(float(p.detach().pow(2).sum().item()) for p in m.parameters()))
        g_norm = math.sqrt(sum(float(p.grad.detach().pow(2).sum().item()) for p in m.parameters() if p.grad is not None))
        ratios.append(p_norm / max(g_norm, 1e-12))
    return float(statistics.median(ratios))

@torch.no_grad()
def eval_bpb(model, arr, seq_len=128, batch_size=32, n_batches=16, seed=777):
    model.eval()
    rng = np.random.default_rng(seed)
    losses = []
    for _ in range(n_batches):
        xb, yb = sample_batch(arr, batch_size, seq_len, rng)
        logits = model(xb)
        loss = F.cross_entropy(logits.view(-1, 256), yb.view(-1))
        val = float(loss.item())
        if not math.isfinite(val):
            return 12.0
        losses.append(val / math.log(2.0))
    model.train()
    return float(statistics.mean(losses))

def train_and_eval(model_fn, train_arr, eval_arr, lr, steps, seed, seq_len=128, batch_size=32, warmup=16):
    torch.manual_seed(seed)
    m = model_fn().to(DEVICE)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.01)
    rng = np.random.default_rng(seed)
    m.train()
    diverged = False
    for step in range(steps):
        if step < warmup:
            cur_lr = lr * float(step + 1) / float(max(1, warmup))
        else:
            prog = (step - warmup) / float(max(1, steps - warmup))
            cur_lr = lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        opt.zero_grad(set_to_none=True)
        xb, yb = sample_batch(train_arr, batch_size, seq_len, rng)
        loss = F.cross_entropy(m(xb).view(-1, 256), yb.view(-1))
        if not torch.isfinite(loss) or float(loss.item()) > 12.0:
            diverged = True
            break
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
    bpb = 12.0 if diverged else eval_bpb(m, eval_arr, seq_len=seq_len, batch_size=batch_size, n_batches=16, seed=9000 + seed)
    return bpb, diverged

def main():
    root = pathlib.Path(__file__).resolve().parent
    rlib = ctypes.CDLL(str(root / "librattle_boundary_engine.so"))
    rlib.rattle_eb_hybrid_f64.argtypes = [ctypes.c_double] * 4 + [ctypes.c_void_p, ctypes.c_size_t]
    rlib.rattle_eb_hybrid_f64.restype = ctypes.c_int64

    def rattle_eb(mu0, local_est, p0, pi):
        out = np.zeros(6, dtype=np.float64)
        rc = rlib.rattle_eb_hybrid_f64(float(mu0), float(local_est), float(p0), float(pi), out.ctypes.data, 6)
        assert rc == 0
        return {
            "est": float(out[0]), "w_local": float(out[1]),
            "risk_hyb": float(out[2]), "risk_shared": float(out[3]),
            "risk_local": float(out[4]), "regime": int(out[5]),
        }

    corpora, corpus_hashes = load_disjoint_corpora()
    print("LOADED_DISJOINT_CORPORA:", json.dumps(corpus_hashes), flush=True)

    # Candidate LR log-grid (9 points spanning 4e-4 to 1.0e-1; includes dual-scale higher LRs)
    LR_GRID_BASE = [3e-4, 6e-4, 1.2e-3, 2.5e-3, 5e-3, 1.0e-2, 2.0e-2, 4.0e-2, 8.0e-2]

    cal_specs = [
        ("cal_tf_d64", "cal_A_py1", lambda: ByteLM("tf", 64, 2, 128, 1.0)),
        ("cal_dyadic_d96", "cal_B_c1", lambda: ByteLM("dyadic", 96, 3, 128, 1.0)),
        ("cal_convmixer_d128", "cal_C_doc1", lambda: ByteLM("convmixer", 128, 2, 128, 1.0)),
    ]

    withheld_specs = [
        ("withheld_tf_wide_d192", "held_D_py2", lambda: ByteLM("tf", 192, 2, 128, 1.0), 1.0),
        ("withheld_dyadic_deep_l4_d80", "held_E_c2", lambda: ByteLM("dyadic", 80, 4, 128, 1.0), 1.0),
        ("withheld_906b_block_d128", "held_F_doc2", lambda: ByteLM("tf_906b", 128, 2, 128, 1.0), 1.0),
        ("withheld_dualscale_906b_surrogate", "held_G_doc3", lambda: ByteLM("tf_906b", 128, 2, 128, 8.0), 8.0),
    ]

    # ---- PHASE 1: Fit Shared Prior strictly on the 3 Calibration Families ----
    cal_results = []
    raw_log_lrs = []
    dim_log_rhos = []
    for name, cname, mfn in cal_specs:
        tr, dv, _ = split_corpus(corpora[cname])
        scale = measure_init_scale(mfn, tr)
        n_params = sum(p.numel() for p in mfn().parameters())
        grid_bpb = {}
        for lr in LR_GRID_BASE[:7]:
            bpb, div = train_and_eval(mfn, tr, dv, lr, steps=140, seed=1001)
            grid_bpb[str(lr)] = round(bpb, 4)
        best_lr = min((float(k) for k in grid_bpb), key=lambda k: grid_bpb[str(k)])
        best_rho = best_lr / scale
        raw_log_lrs.append(math.log(best_lr))
        dim_log_rhos.append(math.log(best_rho))
        cal_results.append({
            "model": name, "corpus": cname, "params": n_params,
            "init_param_grad_ratio": round(scale, 4),
            "best_dev_lr": best_lr, "best_dev_bpb": grid_bpb[str(best_lr)],
            "best_log_rho": round(math.log(best_rho), 4),
            "dev_grid": grid_bpb,
        })
        print(f"CAL {name}: params={n_params} scale={scale:.3f} best_lr={best_lr} bpb={grid_bpb[str(best_lr)]:.4f}", flush=True)

    mu0_raw = float(statistics.mean(raw_log_lrs))
    tau2_raw = max(0.08, float(statistics.variance(raw_log_lrs)))
    mu0_dim = float(statistics.mean(dim_log_rhos))
    tau2_dim = max(0.08, float(statistics.variance(dim_log_rhos)))
    p0_dim = 1.0 / tau2_dim
    # Local single-probe log-LR variance measured empirically from calibration noisy short probes below
    # Measure empirical noise variance sigma^2 of a single 28-step noisy dev probe on calibration models!
    cal_probe_errs = []
    for rec, (_, cname, mfn) in zip(cal_results, cal_specs):
        tr, dv, _ = split_corpus(corpora[cname])
        true_log_lr = math.log(rec["best_dev_lr"])
        for rep in range(6):
            rng_p = np.random.default_rng(5000 + rep * 37 + len(cal_probe_errs))
            # Each noisy single probe tests 3 random candidate LRs for 28 steps on a tiny dev slice
            cands = list(rng_p.choice(LR_GRID_BASE[:7], size=3, replace=False))
            best_c, best_l = None, 1e9
            for c_lr in cands:
                bpb, _ = train_and_eval(mfn, tr, dv[:4096], float(c_lr), steps=28, seed=6000 + rep * 17 + int(c_lr * 1e5), warmup=6)
                if bpb < best_l:
                    best_l, best_c = bpb, float(c_lr)
            cal_probe_errs.append((math.log(best_c) - true_log_lr) ** 2)
    sigma2_probe = max(0.25, float(statistics.mean(cal_probe_errs)))
    prior_summary = {
        "mu0_raw_log_lr": round(mu0_raw, 4),
        "raw_shared_lr": round(math.exp(mu0_raw), 6),
        "tau2_raw": round(tau2_raw, 4),
        "mu0_dim_log_rho": round(mu0_dim, 4),
        "tau2_dim": round(tau2_dim, 4),
        "p0_dim": round(p0_dim, 4),
        "sigma2_single_probe_cal": round(sigma2_probe, 4),
        "crossover_n_local_theory": round(sigma2_probe / tau2_dim, 3),
    }
    print("FITTED_PRIOR:", json.dumps(prior_summary), flush=True)

    # ---- PHASE 2: Evaluate All 4 Policies on the 4 COMPLETELY WITHHELD Models & Disjoint Data ----
    EVIDENCE_LEVELS = [0, 1, 2, 4, 8]
    N_DRAWS = 16
    withheld_reports = []
    agg = {n_loc: {pol: [] for pol in ("raw_absolute_shared", "dimensionless_shared", "local_only", "rattle_eb_hybrid")} for n_loc in EVIDENCE_LEVELS}
    agg_regret = {n_loc: {pol: [] for pol in ("raw_absolute_shared", "dimensionless_shared", "local_only", "rattle_eb_hybrid")} for n_loc in EVIDENCE_LEVELS}

    for name, cname, mfn, wscale in withheld_specs:
        tr, dv, te = split_corpus(corpora[cname])
        n_params = sum(p.numel() for p in mfn().parameters())
        scale = measure_init_scale(mfn, tr)
        # Scale-appropriate evaluation grid (so oracle exists cleanly even for 8x dual-scale model)
        lr_grid = [lr * wscale for lr in LR_GRID_BASE[:7]]

        # Compute full-horizon 3-seed WITHHELD TEST bpb curve for every LR in grid (ground truth evaluator)
        # Plus interpolate smoothly in log-LR space for continuous hybrid predictions, AND run real full-horizon
        # verification at the actual chosen continuous LRs!
        oracle_curve = {}
        for lr in lr_grid:
            seed_bpbs = []
            for sd in (2001, 2002, 2003):
                bpb, _ = train_and_eval(mfn, tr, te, lr, steps=180, seed=sd)
                seed_bpbs.append(bpb)
            oracle_curve[lr] = float(statistics.mean(seed_bpbs))
        oracle_lr = min(lr_grid, key=lambda k: oracle_curve[k])
        oracle_bpb = oracle_curve[oracle_lr]
        print(f"WITHHELD {name}: params={n_params} scale={scale:.3f} oracle_lr={oracle_lr:.5f} oracle_test_bpb={oracle_bpb:.4f}", flush=True)

        # Generate 16 real independent noisy short-horizon (28-step) local dev probes on this withheld model
        real_probes_log_lr = []
        for rep in range(16):
            rng_p = np.random.default_rng(8000 + rep * 41 + n_params)
            cands = list(rng_p.choice(lr_grid, size=3, replace=False))
            best_c, best_l = None, 1e9
            for c_lr in cands:
                bpb, _ = train_and_eval(mfn, tr, dv[:4096], float(c_lr), steps=28, seed=8500 + rep * 13 + int(round(math.log(c_lr) * 100)), warmup=6)
                if bpb < best_l:
                    best_l, best_c = bpb, float(c_lr)
            real_probes_log_lr.append(math.log(best_c))

        # Shared estimates for this withheld model
        lr_raw_shared = math.exp(mu0_raw)
        log_lr_dim_shared = mu0_dim + math.log(scale)
        lr_dim_shared = math.exp(log_lr_dim_shared)

        # Cache full-horizon 3-seed withheld-test evaluations for discrete/rounded LRs to stay fast & exact
        eval_cache = {}
        def eval_policy_lr_exact(cand_lr):
            # Quantize to 2% relative bucket for caching while running genuine full-horizon 3-seed PyTorch training!
            key = round(math.log(max(1e-6, min(1.0, cand_lr))) * 25.0) / 25.0
            if key not in eval_cache:
                lr_actual = math.exp(key)
                s_bpbs = []
                divs = 0
                for sd in (2001, 2002, 2003):
                    bpb, dv_flag = train_and_eval(mfn, tr, te, lr_actual, steps=180, seed=sd)
                    s_bpbs.append(bpb)
                    divs += int(dv_flag)
                eval_cache[key] = (float(statistics.mean(s_bpbs)), divs)
            return eval_cache[key]

        bpb_raw_shared, div_raw = eval_policy_lr_exact(lr_raw_shared)
        bpb_dim_shared, div_dim = eval_policy_lr_exact(lr_dim_shared)

        by_evidence = {}
        for n_loc in EVIDENCE_LEVELS:
            res_draws = {pol: [] for pol in ("raw_absolute_shared", "dimensionless_shared", "local_only", "rattle_eb_hybrid")}
            w_locals = []
            regimes = []
            for d_idx in range(N_DRAWS):
                res_draws["raw_absolute_shared"].append(bpb_raw_shared)
                res_draws["dimensionless_shared"].append(bpb_dim_shared)
                if n_loc == 0:
                    eb = rattle_eb(log_lr_dim_shared, log_lr_dim_shared, p0_dim, 0.0)
                    hyb_lr = math.exp(eb["est"])
                    bpb_hyb, _ = eval_policy_lr_exact(hyb_lr)
                    # Local-only has zero evidence at n_loc=0 -> random baseline pick from grid
                    rng_z = np.random.default_rng(9100 + d_idx + n_params)
                    rand_lr = float(rng_z.choice(lr_grid))
                    bpb_loc, _ = eval_policy_lr_exact(rand_lr)
                else:
                    # Take n_loc consecutive probes (cyclic shift across the 16 real probes)
                    subset = [real_probes_log_lr[(d_idx + k) % 16] for k in range(n_loc)]
                    local_mean = float(statistics.mean(subset))
                    pi = float(n_loc) / sigma2_probe
                    eb = rattle_eb(log_lr_dim_shared, local_mean, p0_dim, pi)
                    hyb_lr = math.exp(eb["est"])
                    loc_lr = math.exp(local_mean)
                    bpb_hyb, _ = eval_policy_lr_exact(hyb_lr)
                    bpb_loc, _ = eval_policy_lr_exact(loc_lr)
                w_locals.append(eb["w_local"])
                regimes.append(eb["regime"])
                res_draws["local_only"].append(bpb_loc)
                res_draws["rattle_eb_hybrid"].append(bpb_hyb)

            summary_ev = {
                "mean_w_local": round(float(statistics.mean(w_locals)), 4),
                "regime": int(regimes[0]),
            }
            for pol in ("raw_absolute_shared", "dimensionless_shared", "local_only", "rattle_eb_hybrid"):
                mb = float(statistics.mean(res_draws[pol]))
                reg = mb - oracle_bpb
                summary_ev[pol] = {
                    "mean_test_bpb": round(mb, 4),
                    "mean_regret_bpb": round(reg, 4),
                    "worst_test_bpb": round(max(res_draws[pol]), 4),
                }
                agg[n_loc][pol].append(mb)
                agg_regret[n_loc][pol].append(reg)
            by_evidence[str(n_loc)] = summary_ev

        withheld_reports.append({
            "model": name, "corpus": cname, "params": n_params, "weight_scale": wscale,
            "init_param_grad_ratio": round(scale, 4),
            "oracle_lr": round(oracle_lr, 6), "oracle_test_bpb": round(oracle_bpb, 4),
            "raw_shared_lr": round(lr_raw_shared, 6), "dim_shared_lr": round(lr_dim_shared, 6),
            "real_probe_log_lrs": [round(x, 4) for x in real_probes_log_lr],
            "by_evidence": by_evidence,
        })
        print(
            f"  -> n=0 hyb={by_evidence['0']['rattle_eb_hybrid']['mean_test_bpb']:.4f} | "
            f"n=1 loc={by_evidence['1']['local_only']['mean_test_bpb']:.4f} vs hyb={by_evidence['1']['rattle_eb_hybrid']['mean_test_bpb']:.4f} | "
            f"n=2 loc={by_evidence['2']['local_only']['mean_test_bpb']:.4f} vs hyb={by_evidence['2']['rattle_eb_hybrid']['mean_test_bpb']:.4f} | "
            f"n=4 loc={by_evidence['4']['local_only']['mean_test_bpb']:.4f} vs hyb={by_evidence['4']['rattle_eb_hybrid']['mean_test_bpb']:.4f} | "
            f"n=8 loc={by_evidence['8']['local_only']['mean_test_bpb']:.4f} vs hyb={by_evidence['8']['rattle_eb_hybrid']['mean_test_bpb']:.4f} "
            f"(raw_shared={bpb_raw_shared:.4f}, dim_shared={bpb_dim_shared:.4f})",
            flush=True,
        )

    aggregate_table = {}
    for n_loc in EVIDENCE_LEVELS:
        aggregate_table[str(n_loc)] = {
            pol: {
                "mean_test_bpb_across_4_withheld": round(float(statistics.mean(agg[n_loc][pol])), 4),
                "mean_regret_bpb_across_4_withheld": round(float(statistics.mean(agg_regret[n_loc][pol])), 4),
            }
            for pol in ("raw_absolute_shared", "dimensionless_shared", "local_only", "rattle_eb_hybrid")
        }

    out = {
        "device": str(DEVICE),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "corpus_hashes": corpus_hashes,
        "calibration_cohort": cal_results,
        "fitted_prior": prior_summary,
        "withheld_models": withheld_reports,
        "aggregate_across_withheld_models": aggregate_table,
    }
    (root / "WITHHELD-POLICY-MEASURED.json").write_text(json.dumps(out, indent=2) + "\n")
    print("AGGREGATE_TABLE:", json.dumps(aggregate_table, indent=2), flush=True)
    print("WITHHELD_POLICY_EVAL_OK", flush=True)

if __name__ == "__main__":
    main()
