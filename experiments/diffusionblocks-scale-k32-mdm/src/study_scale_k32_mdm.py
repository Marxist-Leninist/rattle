"""Unified Rattle PTX v3 GPU Study:
  Part A: Wider Multi-Million-Parameter K=32 Continuous DiffusionBlocks
          (W=192, H=384, heads=6, T=64, B=8, K=32; 9.55M std vs 394K shared-block arms, 3 seeds x 30s)
          + GPU Multi-Sample Probability Mixture (M=1, 4, 16 via db_gpu_scaled_log_softmax + db_gpu_mix_logprobs)
  Part B: Wider Multi-Million-Parameter Discrete Masked DiffusionBlocks (RoPE MDM)
          Integrated with Rattle PTX v2 Stability Kernels
          (W=256, H=512, heads=8, T=64, B=16, L=16; ~8.5M-9.5M params; E2E 16L vs 4x4L vs 8x2L + raw ablation, 3 seeds x 25s)

All linear matmuls run through Rattle-emitted 16x16 tiled sm_75 PTX (rattle_gpu_k16.cubin),
and all stability / EDM / Euler / finite-norm / clip / log-prob mixture ops run through
Rattle-emitted 12-kernel sm_75 PTX v2 (db_kernels_v2.cubin).
"""
import argparse
import hashlib
import json
import math
import os
import pathlib
import statistics
import struct
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

import rattle_hybrid_v3 as rt

DEVICE = torch.device("cuda")
MASK_ID = 256
DATA_DIR = pathlib.Path(os.environ.get("DB_DATA", "./data"))


def load_split(name):
    p = DATA_DIR / f"{name}.bin"
    raw = p.read_bytes()
    return torch.frombuffer(bytearray(raw), dtype=torch.uint8).long(), hashlib.sha256(raw).hexdigest(), len(raw)


def sample_batch(buf, B, T, g_cpu):
    starts = torch.randint(0, len(buf) - T - 1, (B,), generator=g_cpu)
    idx = starts[:, None] + torch.arange(T + 1)[None, :]
    chunk = buf[idx].to(DEVICE, non_blocking=True)
    return chunk[:, :-1].contiguous(), chunk[:, 1:].contiguous()


def fixed_eval_batches(buf, B, T, n_batches, seed):
    g = torch.Generator().manual_seed(seed)
    return [sample_batch(buf, B, T, g) for _ in range(n_batches)]


def build_rope(T, hd, device="cpu"):
    inv = 1.0 / (10000.0 ** (torch.arange(0, hd, 2, device=device, dtype=torch.float32) / hd))
    pos = torch.arange(T, device=device, dtype=torch.float32)
    ang = pos[:, None] * inv[None, :]
    return torch.cos(ang)[None, None, :, :], torch.sin(ang)[None, None, :, :]


def apply_rope(x, cos, sin):
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)


def sinusoidal_t(t_val, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t_val.device, dtype=torch.float32) / max(1, half))
    args = t_val[:, None] * freqs[None, :]
    return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class RattleRopeBlock(nn.Module):
    def __init__(self, d, ff, heads, n_res=1):
        super().__init__()
        self.d = d
        self.heads = heads
        self.hd = d // heads
        self.n1 = nn.LayerNorm(d)
        self.n2 = nn.LayerNorm(d)
        self.qkv = rt.RattleLinear(d, 3 * d)
        self.out = rt.RattleLinear(d, d)
        self.up = rt.RattleLinear(d, ff)
        self.down = rt.RattleLinear(ff, d)
        for m in (self.qkv, self.up):
            nn.init.xavier_uniform_(m.weight)
        gain = 1.0 / math.sqrt(2.0 * max(1, n_res))
        for m in (self.out, self.down):
            nn.init.xavier_uniform_(m.weight, gain=gain)

    def forward(self, x, cos, sin, attn_mask=None):
        B, T, D = x.shape
        qkv = self.qkv(self.n1(x)).reshape(B, T, 3, self.heads, self.hd).permute(2, 0, 3, 1, 4)
        q = apply_rope(qkv[0], cos, sin)
        k = apply_rope(qkv[1], cos, sin)
        rt.COUNT["attention_matmul_fwd_mac"] += 2 * B * T * T * D
        if torch.is_grad_enabled() and q.requires_grad:
            rt.COUNT["attention_matmul_bwd_est_mac"] += 4 * B * T * T * D
        a = F.scaled_dot_product_attention(q, k, qkv[2], attn_mask=attn_mask)
        x = x + self.out(a.transpose(1, 2).contiguous().reshape(B, T, D))
        return x + self.down(F.gelu(self.up(self.n2(x))))


# ============================================================================
# Part A: Wider Multi-Million-Parameter K=32 Continuous DiffusionBlocks
# ============================================================================
class WideK32Model(nn.Module):
    def __init__(self, arm, w=192, h=384, heads=6, t=64, k=32, seed=7201):
        super().__init__()
        torch.manual_seed(seed)
        self.arm = arm
        self.w = w
        self.h = h
        self.t = t
        self.k = k
        self.emb = nn.Embedding(256, w)
        nn.init.normal_(self.emb.weight, std=0.05)
        n_blocks = k if arm == "std_32l_w192" else 1
        n_res = k if arm in ("std_32l_w192", "loop_k32_w192") else 1
        self.blocks = nn.ModuleList([RattleRopeBlock(w, h, heads, n_res=n_res) for _ in range(n_blocks)])
        self.final = nn.LayerNorm(w)
        self.head = rt.RattleLinear(w, 256, init_std=0.02)
        cos1, sin1 = build_rope(t, w // heads, device="cpu")
        self.register_buffer("cos1", cos1)
        self.register_buffer("sin1", sin1)
        self.register_buffer("cos2", torch.cat([cos1, cos1], dim=2))
        self.register_buffer("sin2", torch.cat([sin1, sin1], dim=2))
        self.register_buffer("ar_mask", torch.ones(t, t, dtype=torch.bool).tril())
        g = torch.Generator().manual_seed(332211 + w)
        cb = torch.randn((256, w), generator=g)
        cb = 0.5 * math.sqrt(w) * F.normalize(cb, dim=-1)
        self.register_buffer("codebook", cb)
        self.register_buffer("time_direction", torch.linspace(-1.0, 1.0, w))
        self._db_mask_cached = None

    def get_db_mask(self):
        if self._db_mask_cached is None:
            self._db_mask_cached = rt.db_mask(self.t)
        return self._db_mask_cached

    def forward_ar(self, x):
        h = self.emb(x)
        if self.arm == "std_32l_w192":
            for blk in self.blocks:
                h = blk(h, self.cos1, self.sin1, self.ar_mask)
        else:
            blk = self.blocks[0]
            for _ in range(self.k):
                h = blk(h, self.cos1, self.sin1, self.ar_mask)
        return self.head(self.final(h))

    def denoise(self, x, z, sigma):
        T = x.shape[1]
        s2 = sigma * sigma
        den = s2 + 0.25
        cskip = 0.25 / den
        cout = sigma * 0.5 / den.sqrt()
        cin = den.rsqrt()
        cnoise = sigma.log() / 4.0
        zero = torch.zeros_like(z)
        scaled = rt.blend(z, zero, cin, torch.zeros_like(cin))
        clean = self.emb(x)
        noisy = scaled + cnoise[:, None, None] * self.time_direction
        h = torch.cat([clean, noisy], dim=1)
        f = self.final(self.blocks[0](h, self.cos2, self.sin2, self.get_db_mask())[:, T:])
        return rt.blend(z, f, cskip, cout)

    def _snr_weight(self, sigma):
        w_edm = rt.stable_edm_weight(sigma, w_cap=250004.0, sigma_data_sq=0.25)
        return 1.0 / (0.25 * w_edm)

    def train_step_loss_and_backward(self, x, y, g_cpu):
        B, T = x.shape
        if self.arm in ("std_32l_w192", "loop_k32_w192"):
            logits = self.forward_ar(x)
            loss = F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1))
            loss.backward()
            return float(loss.detach())

        # Sample EDM sigma on log-normal schedule in [0.002, 80.0]
        sigma = torch.exp(torch.randn((B,), generator=g_cpu) * 1.2 - 1.2).clamp(0.002, 80.0).to(DEVICE)
        eps = torch.randn((B, T, self.w), generator=g_cpu).to(DEVICE)
        clean = self.codebook[y]

        if self.arm == "dblock_1pass_w192":
            z = rt.blend(clean, eps, torch.ones_like(sigma), sigma)
            d = self.denoise(x, z, sigma)
            logits = self.head(d)
            ce = F.cross_entropy(logits.transpose(1, 2), y, reduction="none").mean(1)
            w = self._snr_weight(sigma)
            loss = (w * ce).mean()
            loss.backward()
            return float(loss.detach())

        # Detached 2-Pass: Pass 1 backward + free graph, then descending Euler step (zero BPTT) + Pass 2
        z1 = rt.blend(clean, eps, torch.ones_like(sigma), sigma)
        d1 = self.denoise(x, z1, sigma)
        logits1 = self.head(d1)
        ce1 = F.cross_entropy(logits1.transpose(1, 2), y, reduction="none").mean(1)
        loss1 = 0.5 * (self._snr_weight(sigma) * ce1).mean()
        z1_det = z1.detach()
        d1_det = d1.detach()
        l1_val = float(loss1.detach())
        loss1.backward()
        del z1, d1, logits1, ce1, loss1

        with torch.no_grad():
            sigma2 = (sigma * 0.5).clamp(min=0.002)
            z2_rows = []
            for bi in range(B):
                s_cur = float(sigma[bi].item())
                s_nxt = min(float(sigma2[bi].item()), s_cur)
                z2_rows.append(rt.euler(z1_det[bi : bi + 1], d1_det[bi : bi + 1], s_cur, s_nxt))
            z2 = torch.cat(z2_rows, dim=0).detach()

        d2 = self.denoise(x, z2, sigma2)
        logits2 = self.head(d2)
        ce2 = F.cross_entropy(logits2.transpose(1, 2), y, reduction="none").mean(1)
        loss2 = 0.5 * (self._snr_weight(sigma2) * ce2).mean()
        l2_val = float(loss2.detach())
        loss2.backward()
        return l1_val + l2_val

    @torch.no_grad()
    def sample_logits(self, x, eps, steps):
        B = x.shape[0]
        rho, lo, hi = 7.0, 0.002, 80.0
        sig = [(hi ** (1.0 / rho) + (lo ** (1.0 / rho) - hi ** (1.0 / rho)) * i / max(1, steps - 1)) ** rho for i in range(steps)]
        sig[0] = hi
        sig.append(0.0)
        z = hi * eps
        for a, b in zip(sig, sig[1:]):
            d = self.denoise(x, z, torch.full((B,), a, device=x.device))
            z = rt.euler(z, d, a, b)
        return self.head(z)

    @torch.no_grad()
    def eval_bpb(self, batches, eval_seed=9001, draws=4, tau=1.0):
        self.eval()
        tot_nats, tot_tok = 0.0, 0
        ng = torch.Generator().manual_seed(eval_seed)
        for x, y in batches:
            if self.arm in ("std_32l_w192", "loop_k32_w192"):
                lp = rt.scaled_log_softmax(self.forward_ar(x), tau=tau)
            else:
                lp_draws = []
                for _ in range(draws):
                    eps = torch.randn((x.shape[0], x.shape[1], self.w), generator=ng).to(DEVICE)
                    lp_draws.append(rt.scaled_log_softmax(self.sample_logits(x, eps, self.k), tau=tau))
                lp = lp_draws[0] if draws == 1 else rt.mix_logprobs(torch.stack(lp_draws, dim=0).contiguous())
            nll = F.nll_loss(lp.reshape(-1, 256), y.reshape(-1), reduction="sum")
            tot_nats += float(nll.item())
            tot_tok += y.numel()
        self.train()
        return (tot_nats / tot_tok) / math.log(2.0)


# ============================================================================
# Part B: Wider Multi-Million-Parameter Discrete Masked DiffusionBlocks (MDM)
#         Integrated with Rattle PTX v2 Stability Kernels
# ============================================================================
class WideDiscreteMDM(nn.Module):
    def __init__(self, n_blocks, d=256, ff=512, heads=8, t=64, n_layers=16, seed=7201):
        super().__init__()
        torch.manual_seed(seed)
        self.n_blocks = n_blocks
        self.partitioned = n_blocks > 1
        self.d = d
        self.t = t
        self.n_layers = n_layers
        self.lpb = n_layers // n_blocks
        self.t_min = 0.05
        cos1, sin1 = build_rope(t, d // heads, device="cpu")
        self.register_buffer("cos1", cos1)
        self.register_buffer("sin1", sin1)
        self.embs = nn.ModuleList([nn.Embedding(257, d) for _ in range(n_blocks)])
        for e in self.embs:
            nn.init.normal_(e.weight, std=0.05)
        self.t_projs = nn.ModuleList([rt.RattleLinear(d, d, init_std=0.02) for _ in range(n_blocks)])
        self.groups = nn.ModuleList([
            nn.ModuleList([RattleRopeBlock(d, ff, heads, n_res=self.lpb) for _ in range(self.lpb)])
            for _ in range(n_blocks)
        ])
        self.finals = nn.ModuleList([nn.LayerNorm(d) for _ in range(n_blocks)])
        self.heads = nn.ModuleList([rt.RattleLinear(d, 256, init_std=0.02) for _ in range(n_blocks)])

    def block_for_t(self, t_scalar):
        if self.n_blocks == 1:
            return 0
        u = max(0.0, min(0.999999, (t_scalar - self.t_min) / (1.0 - self.t_min)))
        return min(self.n_blocks - 1, int(u * self.n_blocks))

    def forward_at_t(self, z_t, t_scalar, blk_override=None):
        B = z_t.shape[0]
        b = self.block_for_t(t_scalar) if blk_override is None else blk_override
        t_sin = sinusoidal_t(torch.full((B,), t_scalar * 10.0, device=z_t.device), self.d)
        h = self.embs[b](z_t) + 0.1 * self.t_projs[b](t_sin)[:, None, :]
        for blk in self.groups[b]:
            h = blk(h, self.cos1, self.sin1, None)
        return self.heads[b](self.finals[b](h))

    def train_rb_loss(self, x0, t_scalar, g_cpu, blk_override=None):
        B, T = x0.shape
        mask = (torch.rand((B, T), generator=g_cpu) < t_scalar).to(DEVICE)
        if not mask.any():
            mask[:, 0] = True
        z_t = torch.where(mask, torch.full_like(x0, MASK_ID), x0)
        logits = self.forward_at_t(z_t, t_scalar, blk_override=blk_override)
        return F.cross_entropy(logits[mask], x0[mask])

    @torch.no_grad()
    def eval_exact_nelbo_bpb(self, eval_batches, n_t=16, seed=4242):
        self.eval()
        g_ev = torch.Generator().manual_seed(seed)
        ts = [self.t_min + (1.0 - self.t_min) * (i + 0.5) / n_t for i in range(n_t)]
        tot_nats, n_evals = 0.0, 0
        bucket_sum = [0.0] * 4
        bucket_cnt = [0] * 4
        t0 = time.perf_counter()
        for x0, _ in eval_batches:
            B, T = x0.shape
            for t_s in ts:
                mask = (torch.rand((B, T), generator=g_ev) < t_s).to(DEVICE)
                if not mask.any():
                    mask[:, 0] = True
                z_t = torch.where(mask, torch.full_like(x0, MASK_ID), x0)
                logits = self.forward_at_t(z_t, t_s)
                lp = rt.scaled_log_softmax(logits, tau=1.0)
                ce = F.nll_loss(lp.reshape(-1, 256), x0.reshape(-1), reduction="none").reshape(B, T)
                val_n = float(((ce * mask.float()).mean() / t_s).item())
                tot_nats += val_n
                n_evals += 1
                q_idx = min(3, int(((t_s - self.t_min) / (1.0 - self.t_min)) * 4.0))
                bucket_sum[q_idx] += val_n
                bucket_cnt[q_idx] += 1
        torch.cuda.synchronize()
        eval_ms = (time.perf_counter() - t0) * 1000.0
        self.train()
        overall_bpb = (tot_nats / n_evals) / math.log(2.0)
        by_bucket = [round((bucket_sum[i] / max(1, bucket_cnt[i])) / math.log(2.0), 4) for i in range(4)]
        return overall_bpb, by_bucket, round(eval_ms, 1)


_DTYPE_MAP = {
    torch.float32: ("F32", 4),
    torch.float16: ("F16", 2),
    torch.bfloat16: ("BF16", 2),
    torch.int64: ("I64", 8),
    torch.int32: ("I32", 4),
    torch.uint8: ("U8", 1),
    torch.bool: ("BOOL", 1),
}
_REV_DTYPE = {v[0]: k for k, v in _DTYPE_MAP.items()}


def save_safetensors_verified(state_dict, out_path, meta):
    """Pure-Python zero-pickle Safetensors writer + byte-exact round-trip verification."""
    clean = {k: v.detach().cpu().contiguous() for k, v in sorted(state_dict.items())}
    header = {"__metadata__": {str(k): str(v) for k, v in meta.items()}}
    blobs = []
    offset = 0
    for k, t in clean.items():
        dt_str, itemsize = _DTYPE_MAP[t.dtype]
        b = t.numpy().tobytes() if t.dtype != torch.bfloat16 else t.view(torch.uint16).numpy().tobytes()
        assert len(b) == t.numel() * itemsize
        header[k] = {"dtype": dt_str, "shape": list(t.shape), "data_offsets": [offset, offset + len(b)]}
        blobs.append(b)
        offset += len(b)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    hdr_bytes += b" " * pad
    raw = struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + b"".join(blobs)
    pathlib.Path(out_path).write_bytes(raw)
    # Byte-exact round-trip verification
    r_raw = pathlib.Path(out_path).read_bytes()
    hdr_len = struct.unpack_from("<Q", r_raw, 0)[0]
    r_hdr = json.loads(r_raw[8 : 8 + hdr_len].decode("utf-8"))
    data_base = 8 + hdr_len
    for k, t in clean.items():
        info = r_hdr[k]
        lo, hi = info["data_offsets"]
        got = r_raw[data_base + lo : data_base + hi]
        want = t.numpy().tobytes() if t.dtype != torch.bfloat16 else t.view(torch.uint16).numpy().tobytes()
        assert got == want and info["shape"] == list(t.shape), f"roundtrip mismatch {k}"
    return {"file": pathlib.Path(out_path).name, "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest(), "tensors": len(clean)}


def fit_val_tau(model, val_batches, eval_seed, draws=4):
    best_tau, best_bpb = 1.0, float("inf")
    for tau in (0.70, 0.80, 0.90, 1.00, 1.15, 1.30, 1.50):
        bpb = model.eval_bpb(val_batches, eval_seed=eval_seed, draws=draws, tau=tau)
        if bpb < best_bpb:
            best_bpb = bpb
            best_tau = tau
    return best_tau, round(best_bpb, 4)


def run_part_a(tr_buf, va_buf, te_buf, seeds, wall_s, out_dir, weights_dir):
    W, H, HEADS, T, B, K = 192, 384, 6, 64, 8, 32
    val_batches = fixed_eval_batches(va_buf, B, T, 8, seed=8101)
    test_batches = fixed_eval_batches(te_buf, B, T, 16, seed=8201)
    width_inv_cap = round(10.0 * math.sqrt(32.0 / W), 4)  # 4.0825 at W=192
    # (arm_label, model_arm, head_cap, lr_base, is_primary)
    primary_specs = [
        ("std_32l_w192", "std_32l_w192", 0.0, 1e-3, True),
        ("loop_k32_w192", "loop_k32_w192", 0.0, 1e-3, True),
        ("dblock_1pass_w192", "dblock_1pass_w192", width_inv_cap, 5e-4, True),
        ("dblock_2pass_w192", "dblock_2pass_w192", width_inv_cap, 5e-4, True),
    ]
    run_specs = [(lbl, marm, cap, lr, prim, s) for s in seeds for (lbl, marm, cap, lr, prim) in primary_specs]
    # Explicit width-scaling ablation on seed[0]: unscaled v2 head cap 10.0 at W=192
    run_specs.append(("dblock_1pass_w192_unscaled_cap", "dblock_1pass_w192", 10.0, 5e-4, False, seeds[0]))

    results = []
    weights_manifest = []
    probe_interval = {"std_32l_w192": 40, "loop_k32_w192": 40, "dblock_1pass_w192": 200, "dblock_2pass_w192": 120}

    for arm_label, model_arm, head_cap, lr_base, is_primary, seed in run_specs:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        rt.reset_counts()
        model = WideK32Model(model_arm, w=W, h=H, heads=HEADS, t=T, k=K, seed=seed).to(DEVICE)
        params = list(model.parameters())
        n_params = sum(p.numel() for p in params)
        opt = torch.optim.AdamW(params, lr=lr_base, weight_decay=0.01)
        g_cpu = torch.Generator().manual_seed(seed * 31 + 7)
        is_db = model_arm in ("dblock_1pass_w192", "dblock_2pass_w192")

        # 2 warmup steps so steady-state AdamW buffers are allocated before measuring activation VRAM
        for _ in range(2):
            x, y = sample_batch(tr_buf, B, T, g_cpu)
            opt.zero_grad(set_to_none=True)
            model.train_step_loss_and_backward(x, y, g_cpu)
            ok, _ = rt.rattle_grad_guard(params, max_norm=1.0)
            if ok:
                opt.step()
                if is_db and head_cap > 0.0:
                    rt.rattle_param_norm_cap(model.head.weight, max_norm=head_cap)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        pre_mem = torch.cuda.memory_allocated()

        best_val = float("inf")
        best_state = None
        best_step = 0
        first_hit_45 = None
        first_hit_50 = None
        curve = []
        steps = 0
        train_wall = 0.0
        p_every = probe_interval[model_arm]

        while train_wall < wall_s:
            frac = min(1.0, train_wall / max(1e-6, wall_s))
            lr_now = lr_base * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * frac)))
            for pg in opt.param_groups:
                pg["lr"] = lr_now
            t0 = time.perf_counter()
            x, y = sample_batch(tr_buf, B, T, g_cpu)
            opt.zero_grad(set_to_none=True)
            model.train_step_loss_and_backward(x, y, g_cpu)
            ok, _ = rt.rattle_grad_guard(params, max_norm=1.0)
            if ok:
                opt.step()
                if is_db and head_cap > 0.0:
                    rt.rattle_param_norm_cap(model.head.weight, max_norm=head_cap)
            torch.cuda.synchronize()
            train_wall += time.perf_counter() - t0
            steps += 1

            if steps % p_every == 0 or train_wall >= wall_s:
                vb = model.eval_bpb(val_batches, eval_seed=9100 + seed, draws=4, tau=1.0)
                curve.append({"step": steps, "train_s": round(train_wall, 3), "val_bpb": round(vb, 4)})
                if vb < best_val:
                    best_val = vb
                    best_step = steps
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                if first_hit_50 is None and vb <= 5.0:
                    first_hit_50 = {"step": steps, "train_s": round(train_wall, 3), "val_bpb": round(vb, 4)}
                if first_hit_45 is None and vb <= 4.5:
                    first_hit_45 = {"step": steps, "train_s": round(train_wall, 3), "val_bpb": round(vb, 4)}

        peak_total_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
        peak_act_mb = round((torch.cuda.max_memory_allocated() - pre_mem) / (1024 * 1024), 2)
        head_norm_final = round(float(model.head.weight.detach().norm().item()), 4)
        counts_snap = dict(rt.COUNT)

        final_test_m4 = model.eval_bpb(test_batches, eval_seed=9500 + seed, draws=4, tau=1.0)
        final_test_m1 = model.eval_bpb(test_batches, eval_seed=9500 + seed, draws=1, tau=1.0) if is_db else final_test_m4
        final_test_m16 = model.eval_bpb(test_batches, eval_seed=9500 + seed, draws=16, tau=1.0) if is_db else final_test_m4

        if seed == seeds[0] and is_primary:
            weights_manifest.append(save_safetensors_verified(
                model.state_dict(), weights_dir / f"partA_{arm_label}_final_s{seed}.safetensors",
                {"part": "A", "arm": arm_label, "seed": seed, "kind": "final", "test_bpb": round(final_test_m4, 4)}
            ))

        # Evaluate Rattle monotonic rollback checkpoint + strictly validation-only tau* calibration
        rb_test_m1, rb_test_m4, rb_test_m16 = final_test_m1, final_test_m4, final_test_m16
        tau_star, val_cal_bpb = 1.0, round(best_val, 4)
        cal_test_m1, cal_test_m4, cal_test_m16 = final_test_m1, final_test_m4, final_test_m16
        if best_state is not None:
            model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
            rb_test_m4 = model.eval_bpb(test_batches, eval_seed=9500 + seed, draws=4, tau=1.0)
            rb_test_m1 = model.eval_bpb(test_batches, eval_seed=9500 + seed, draws=1, tau=1.0) if is_db else rb_test_m4
            rb_test_m16 = model.eval_bpb(test_batches, eval_seed=9500 + seed, draws=16, tau=1.0) if is_db else rb_test_m4
            if is_db:
                tau_star, val_cal_bpb = fit_val_tau(model, val_batches, eval_seed=9100 + seed, draws=4)
                cal_test_m1 = model.eval_bpb(test_batches, eval_seed=9500 + seed, draws=1, tau=tau_star)
                cal_test_m4 = model.eval_bpb(test_batches, eval_seed=9500 + seed, draws=4, tau=tau_star)
                cal_test_m16 = model.eval_bpb(test_batches, eval_seed=9500 + seed, draws=16, tau=tau_star)
            else:
                cal_test_m1, cal_test_m4, cal_test_m16 = rb_test_m4, rb_test_m4, rb_test_m4
            if seed == seeds[0] and is_primary and is_db:
                weights_manifest.append(save_safetensors_verified(
                    model.state_dict(), weights_dir / f"partA_{arm_label}_rollback_s{seed}.safetensors",
                    {"part": "A", "arm": arm_label, "seed": seed, "kind": "rollback", "test_bpb": round(rb_test_m4, 4), "tau_star": tau_star}
                ))

        rec = {
            "part": "A", "arm": arm_label, "is_primary": is_primary, "seed": seed,
            "w": W, "h": H, "heads": HEADS, "t": T, "k": K, "b": B,
            "lr_base": lr_base, "head_max_norm_cap": head_cap,
            "params": n_params, "steps": steps, "tokens": steps * B * T,
            "train_wall_s": round(train_wall, 3), "ms_per_step": round((train_wall * 1000.0) / max(1, steps), 3),
            "tok_per_s": round((steps * B * T) / max(1e-6, train_wall), 1),
            "peak_total_vram_mb": peak_total_mb, "peak_act_vram_mb": peak_act_mb,
            "head_norm_final": head_norm_final, "best_val_step": best_step, "best_val_bpb": round(best_val, 4),
            "first_hit_le_5_0": first_hit_50, "first_hit_le_4_5": first_hit_45,
            "final_test_bpb_m1": round(final_test_m1, 4), "final_test_bpb_m4": round(final_test_m4, 4),
            "final_test_bpb_m16": round(final_test_m16, 4),
            "rollback_test_bpb_m1": round(rb_test_m1, 4), "rollback_test_bpb_m4": round(rb_test_m4, 4),
            "rollback_test_bpb_m16": round(rb_test_m16, 4),
            "val_tau_star": tau_star, "val_cal_bpb": val_cal_bpb,
            "cal_test_bpb_m1": round(cal_test_m1, 4), "cal_test_bpb_m4": round(cal_test_m4, 4),
            "cal_test_bpb_m16": round(cal_test_m16, 4),
            "raw_index": round((8.0 - final_test_m4) / max(1e-6, train_wall), 5),
            "rattle_counts": counts_snap, "curve": curve,
        }
        results.append(rec)
        print(f"[PartA] {arm_label:30s} s={seed} params={n_params:9,d} steps={steps:4d} "
              f"{rec['ms_per_step']:6.2f}ms act={peak_act_mb:6.2f}MB ||h||={head_norm_final:5.2f} "
              f"fin_m4={final_test_m4:.4f} rb_m4={rb_test_m4:.4f} rb_m16={rb_test_m16:.4f} "
              f"tau*={tau_star:.2f} cal_m16={cal_test_m16:.4f}", flush=True)
        del model, opt, best_state
        torch.cuda.empty_cache()

    (out_dir / "partA_results.json").write_text(json.dumps(results, indent=2))
    return results, weights_manifest


def run_part_b(tr_buf, va_buf, te_buf, seeds, wall_s, out_dir, weights_dir):
    D, FF, HEADS, T, B, L = 256, 512, 8, 64, 16, 16
    val_batches = fixed_eval_batches(va_buf, B, T, 4, seed=8301)
    test_batches = fixed_eval_batches(te_buf, B, T, 8, seed=8401)
    arms = [
        ("mdm_e2e_16l_w256", 1, True),
        ("mdm_part_4x4l_w256", 4, True),
        ("mdm_part_8x2l_w256", 8, True),
    ]
    results = []
    weights_manifest = []
    probe_interval = {1: 40, 4: 150, 8: 250}

    # Include raw-unguarded ablation for 4x4L on seed[0]
    run_specs = [(arm, nb, stab, s) for s in seeds for (arm, nb, stab) in arms]
    run_specs.append(("mdm_part_4x4l_w256_raw", 4, False, seeds[0]))

    for arm, n_blocks, use_rattle_stab, seed in run_specs:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        rt.reset_counts()
        model = WideDiscreteMDM(n_blocks=n_blocks, d=D, ff=FF, heads=HEADS, t=T, n_layers=L, seed=seed).to(DEVICE)
        params = list(model.parameters())
        n_params = sum(p.numel() for p in params)
        lr_base = 1.5e-3
        opt = torch.optim.AdamW(params, lr=lr_base, weight_decay=0.01)
        g_cpu = torch.Generator().manual_seed(seed * 53 + 19)

        # Warm up every partition block so ALL AdamW exp_avg/exp_avg_sq buffers are allocated
        # before pre_mem is captured; peak_act_mb then measures pure activation + gradient VRAM.
        for w_i in range(max(2, n_blocks)):
            x0, _ = sample_batch(tr_buf, B, T, g_cpu)
            blk = w_i % n_blocks
            t_lo = model.t_min + (1.0 - model.t_min) * (blk / n_blocks)
            t_hi = model.t_min + (1.0 - model.t_min) * ((blk + 1) / n_blocks)
            t_s = t_lo + (t_hi - t_lo) * float(torch.rand(1, generator=g_cpu).item())
            opt.zero_grad(set_to_none=True)
            model.train_rb_loss(x0, t_s, g_cpu, blk_override=blk).backward()
            if use_rattle_stab:
                ok, _ = rt.rattle_grad_guard(params, max_norm=1.0)
                if ok:
                    opt.step()
            else:
                opt.step()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        pre_mem = torch.cuda.memory_allocated()

        best_val = float("inf")
        best_state = None
        best_step = 0
        curve = []
        steps = 0
        train_wall = 0.0
        p_every = probe_interval[n_blocks]

        while train_wall < wall_s:
            frac = min(1.0, train_wall / max(1e-6, wall_s))
            if use_rattle_stab:
                lr_now = lr_base * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * frac)))
                for pg in opt.param_groups:
                    pg["lr"] = lr_now
            t0 = time.perf_counter()
            x0, _ = sample_batch(tr_buf, B, T, g_cpu)
            blk = steps % n_blocks
            t_lo = model.t_min + (1.0 - model.t_min) * (blk / n_blocks)
            t_hi = model.t_min + (1.0 - model.t_min) * ((blk + 1) / n_blocks)
            t_s = t_lo + (t_hi - t_lo) * float(torch.rand(1, generator=g_cpu).item())
            opt.zero_grad(set_to_none=True)
            model.train_rb_loss(x0, t_s, g_cpu, blk_override=blk).backward()
            if use_rattle_stab:
                ok, _ = rt.rattle_grad_guard(params, max_norm=1.0)
                if ok:
                    opt.step()
            else:
                opt.step()
            torch.cuda.synchronize()
            train_wall += time.perf_counter() - t0
            steps += 1

            if steps % p_every == 0 or train_wall >= wall_s:
                vb, _, _ = model.eval_exact_nelbo_bpb(val_batches, n_t=16, seed=9200 + seed)
                curve.append({"step": steps, "train_s": round(train_wall, 3), "val_nelbo_bpb": round(vb, 4)})
                if vb < best_val:
                    best_val = vb
                    best_step = steps
                    if use_rattle_stab:
                        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        peak_total_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
        peak_act_mb = round((torch.cuda.max_memory_allocated() - pre_mem) / (1024 * 1024), 2)
        counts_snap = dict(rt.COUNT)

        final_test_bpb, final_buckets, eval_ms = model.eval_exact_nelbo_bpb(test_batches, n_t=16, seed=9600 + seed)
        rb_test_bpb, rb_buckets = final_test_bpb, final_buckets
        if use_rattle_stab and best_state is not None:
            model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
            rb_test_bpb, rb_buckets, _ = model.eval_exact_nelbo_bpb(test_batches, n_t=16, seed=9600 + seed)

        if seed == seeds[0] and use_rattle_stab:
            weights_manifest.append(save_safetensors_verified(
                model.state_dict(), weights_dir / f"partB_{arm}_s{seed}.safetensors",
                {"part": "B", "arm": arm, "seed": seed, "n_blocks": n_blocks, "nelbo_bpb": round(rb_test_bpb, 4)}
            ))

        rec = {
            "part": "B", "arm": arm, "seed": seed, "d": D, "ff": FF, "heads": HEADS, "t": T, "b": B,
            "n_layers": L, "n_blocks": n_blocks, "layers_per_block": L // n_blocks,
            "rattle_stability_enabled": use_rattle_stab, "params": n_params, "steps": steps, "tokens": steps * B * T,
            "train_wall_s": round(train_wall, 3), "ms_per_step": round((train_wall * 1000.0) / max(1, steps), 3),
            "tok_per_s": round((steps * B * T) / max(1e-6, train_wall), 1),
            "peak_total_vram_mb": peak_total_mb, "peak_act_vram_mb": peak_act_mb,
            "best_val_step": best_step, "best_val_nelbo_bpb": round(best_val, 4),
            "final_test_nelbo_bpb": round(final_test_bpb, 4), "final_buckets": final_buckets,
            "rollback_test_nelbo_bpb": round(rb_test_bpb, 4), "rollback_buckets": rb_buckets,
            "eval_16step_ms": eval_ms,
            "raw_index": round((8.0 - final_test_bpb) / max(1e-6, train_wall), 5),
            "rattle_counts": counts_snap, "curve": curve,
        }
        results.append(rec)
        print(f"[PartB] {arm:22s} s={seed} params={n_params:9,d} steps={steps:4d} "
              f"{rec['ms_per_step']:6.2f}ms act={peak_act_mb:6.2f}MB "
              f"final_nelbo={final_test_bpb:.4f} rb={rb_test_bpb:.4f} eval16={eval_ms:.1f}ms buckets={rb_buckets}", flush=True)
        del model, opt, best_state
        torch.cuda.empty_cache()

    (out_dir / "partB_results.json").write_text(json.dumps(results, indent=2))
    return results, weights_manifest


def summarize_group(rows, metric_key, rb_key):
    by_arm = {}
    for r in rows:
        by_arm.setdefault(r["arm"], []).append(r)
    out = {}
    for arm, items in by_arm.items():
        vals = [x[metric_key] for x in items]
        rbs = [x[rb_key] for x in items]
        idxs = [x["raw_index"] for x in items]
        entry = {
            "n_seeds": len(items),
            "params": items[0]["params"],
            "mean_steps": round(statistics.mean(x["steps"] for x in items), 1),
            "mean_ms_per_step": round(statistics.mean(x["ms_per_step"] for x in items), 3),
            "mean_peak_act_mb": round(statistics.mean(x["peak_act_vram_mb"] for x in items), 2),
            "mean_peak_total_mb": round(statistics.mean(x["peak_total_vram_mb"] for x in items), 2),
            "final_mean": round(statistics.mean(vals), 4),
            "final_std": round(statistics.stdev(vals), 4) if len(vals) > 1 else 0.0,
            "rollback_mean": round(statistics.mean(rbs), 4),
            "rollback_std": round(statistics.stdev(rbs), 4) if len(rbs) > 1 else 0.0,
            "raw_index_mean": round(statistics.mean(idxs), 5),
        }
        if "rollback_test_bpb_m16" in items[0]:
            entry["rollback_m1_mean"] = round(statistics.mean(x["rollback_test_bpb_m1"] for x in items), 4)
            entry["rollback_m16_mean"] = round(statistics.mean(x["rollback_test_bpb_m16"] for x in items), 4)
            entry["cal_m16_mean"] = round(statistics.mean(x["cal_test_bpb_m16"] for x in items), 4)
            entry["tau_star_mean"] = round(statistics.mean(x["val_tau_star"] for x in items), 3)
        if "eval_16step_ms" in items[0]:
            entry["eval_16step_ms_mean"] = round(statistics.mean(x["eval_16step_ms"] for x in items), 1)
        out[arm] = entry
    best_idx = max(v["raw_index_mean"] for v in out.values())
    for v in out.values():
        v["norm_index"] = round(100.0 * v["raw_index_mean"] / max(1e-9, best_idx), 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", default=".")
    ap.add_argument("--seeds", default="7201,7202,7203")
    ap.add_argument("--wall-a", type=float, default=30.0)
    ap.add_argument("--wall-b", type=float, default=25.0)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    wdir = pathlib.Path(args.work_dir)
    out_dir = wdir / ("smoke_out" if args.smoke else "results")
    weights_dir = wdir / ("smoke_weights" if args.smoke else "weights_safetensors")
    out_dir.mkdir(parents=True, exist_ok=True)
    weights_dir.mkdir(parents=True, exist_ok=True)

    rt.load(wdir / "rattle_gpu_k16.cubin", wdir / "db_kernels_v2.cubin")
    qual = rt.qualify_hybrid_v3()
    print("=== QUALIFY HYBRID V3 ===", json.dumps(qual), flush=True)

    tr_buf, tr_sha, tr_n = load_split("train")
    va_buf, va_sha, va_n = load_split("validation")
    te_buf, te_sha, te_n = load_split("test")
    data_receipt = {"train": {"bytes": tr_n, "sha256": tr_sha}, "validation": {"bytes": va_n, "sha256": va_sha}, "test": {"bytes": te_n, "sha256": te_sha}}

    seeds = [int(s) for s in args.seeds.split(",")]
    if args.smoke:
        seeds = [seeds[0]]
        args.wall_a = 4.0
        args.wall_b = 4.0

    t_all = time.perf_counter()
    res_a, wm_a = run_part_a(tr_buf, va_buf, te_buf, seeds, args.wall_a, out_dir, weights_dir)
    res_b, wm_b = run_part_b(tr_buf, va_buf, te_buf, seeds, args.wall_b, out_dir, weights_dir)
    total_wall = round(time.perf_counter() - t_all, 2)

    weights_all = wm_a + wm_b
    (weights_dir / "WEIGHTS_MANIFEST.json").write_text(json.dumps(weights_all, indent=2) + "\n")

    summary = {
        "schema": "rattle-dblock-scale-k32-mdm.summary.v1",
        "device": torch.cuda.get_device_name(0),
        "sm": "sm_75",
        "total_wall_s": total_wall,
        "qualify_hybrid_v3": qual,
        "data_receipt": data_receipt,
        "partA_summary": summarize_group([r for r in res_a if r["is_primary"]], "final_test_bpb_m4", "rollback_test_bpb_m4"),
        "partA_ablation_unscaled_cap": [r for r in res_a if not r["is_primary"]],
        "partB_summary": summarize_group([r for r in res_b if r["rattle_stability_enabled"]], "final_test_nelbo_bpb", "rollback_test_nelbo_bpb"),
        "partB_ablation_raw": [r for r in res_b if not r["rattle_stability_enabled"]],
        "weights_manifest": weights_all,
    }
    (out_dir / "SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\n=== PART A SUMMARY ===", json.dumps(summary["partA_summary"], indent=2))
    print("\n=== PART B SUMMARY ===", json.dumps(summary["partB_summary"], indent=2))
    print(f"STUDY_COMPLETE total_wall_s={total_wall} weights={len(weights_all)}", flush=True)


if __name__ == "__main__":
    main()
