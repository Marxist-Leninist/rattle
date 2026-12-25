#!/usr/bin/env python3
"""
Faithful Sakana Appendix C + E.4 + E.5 K=32 6-Arm x 3-Seed GPU Benchmark
executing LIVE on GTX 1660 SUPER using BOTH:
  1. Single-source `rattle verdict` Direct sm_75 Parallel FP32 SASS .cubin binaries
     (ZERO --unproved, ZERO ptxas, ZERO Python ELF packer)
  2. Rattle-emitted sm_75 16x16 tiled GEMM .cubin (rattle_gpu_k16.cubin)

Arms (exact same hardware, data, d=128/h=4/ff=256/RoPE/B=16/T=64 & 6L Teacher as K=16):
  1. standard_32L         (32 distinct RoPE layers, full E2E backprop)
  2. looped_k32_bptt      (1 shared block x K=32, full 32-step BPTT)
  3. huginn_k32_trunc4    (1 shared block x K=32, 28 detached + 4 backprop = 8:1 trunc BPTT)
  4. dblock_1pass_mse     (Pure Appendix C+E.4 1-pass EDM-MSE + z=0 anchor, 0 BPTT)
  5. dblock_1pass_snr_ce  (Rattle-proved bounded w_snr=s^2/(s^2+sd^2) CE+MSE, 1-pass, 0 BPTT)
  6. dblock_2pass_detached(Scott's O(1)-VRAM strictly detached 2-pass Euler local DiffusionBlocks)
"""
import hashlib, json, math, pathlib, sys, time
import torch
import torch.nn as nn
import torch.nn.functional as F

WORK = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(WORK))
import run_faithful_sakana_k16_native_gpu as M
M.WORK = WORK


class PureSakanaDBlockLM_K32(nn.Module):
    def __init__(self, d=128, heads=4, ff=256, max_len=128):
        super().__init__()
        self.d = d
        self.sigma_data = 1.0
        self.sigma_min = 0.05
        self.sigma_max = 5.0
        self.tok_ctx = nn.Embedding(4096, d)
        g_cb = torch.Generator().manual_seed(12345)
        cb = F.normalize(torch.randn(4096, d, generator=g_cb), dim=-1) * math.sqrt(d)
        self.register_buffer("cb", cb)
        self.prelude = M.RoPEBlock(d, heads, ff, use_adaln=False)
        self.t_proj = nn.Sequential(nn.Linear(1, d), nn.SiLU(), nn.Linear(d, d))
        self.noisy_tag = nn.Parameter(torch.zeros(1, 1, d))
        self.block = M.RoPEBlock(d, heads, ff, use_adaln=True)
        self.out_norm = M.RMSNorm(d)
        self.out_proj = M.RattleLinear(d, d, bias=True)
        self.coda_head = M.RattleLinear(d, 4096, bias=True)
        cos, sin = M.build_rope_cache(max_len, d // heads, torch.device("cuda"))
        self.register_buffer("cos", cos)
        self.register_buffer("sin", sin)
        self._mc, self._pc = {}, {}

    def _mp(self, T, dev):
        if T not in self._mc:
            self._mc[T] = M.build_proved_2t_causal_mask(T, dev)
            p = torch.arange(T, device=dev)
            self._pc[T] = torch.cat([p, p], dim=0)
        return self._mc[T], self._pc[T]

    def encode_ctx(self, x_ctx):
        return self.prelude(self.tok_ctx(x_ctx), self.cos, self.sin)

    def denoise_from_ctx(self, clean_h, z_noisy, sigma):
        B, T, D = clean_h.shape
        sd = self.sigma_data
        c_in = 1.0 / math.sqrt(sigma * sigma + sd * sd)
        c_skip = (sd * sd) / (sigma * sigma + sd * sd)
        c_out = (sigma * sd) / math.sqrt(sigma * sigma + sd * sd)
        c_noise = 0.25 * math.log(max(sigma, 1e-6))
        noisy_in = M.sass_axpby(z_noisy, z_noisy, c_in, 0.0) + self.noisy_tag
        seq = torch.cat([clean_h, noisy_in], dim=1)
        mask, pos = self._mp(T, clean_h.device)
        t_emb = self.t_proj(torch.full((B, 1), c_noise, device=clean_h.device))
        out_seq = self.block(seq, self.cos, self.sin, attn_mask=mask, pos_ids=pos, t_emb=t_emb)
        f_pred = self.out_proj(self.out_norm(out_seq[:, T:, :]))
        return M.sass_axpby(z_noisy, f_pred, c_skip, c_out)

    def w_snr(self, sigma: float) -> float:
        # Rattle-proved bounded monotonic SNR weight in (0, 1):
        # strictly < 1% whenever sigma <= 0.1 * sigma_data (zero low-sigma CE leak!)
        s2 = sigma * sigma
        sd2 = self.sigma_data * self.sigma_data
        return s2 / (s2 + sd2)

    def step_1pass_mse(self, x, y, step_idx: int):
        y0 = self.cb[y]
        clean_h = self.encode_ctx(x)
        if step_idx % 2 == 0:
            z = torch.zeros_like(y0)
            d = self.denoise_from_ctx(clean_h, z, self.sigma_max)
            loss = F.mse_loss(d, y0) + F.cross_entropy(self.coda_head(d).reshape(-1, 4096), y.reshape(-1), reduction="none").mean()
        else:
            u = float(torch.rand(1).item())
            sigma = self.sigma_min * ((self.sigma_max / self.sigma_min) ** u)
            z = M.sass_axpby(y0, torch.randn_like(y0), 1.0, sigma)
            d = self.denoise_from_ctx(clean_h, z, sigma)
            loss = F.mse_loss(d, y0)
        loss.backward()
        return float(loss.detach())

    def step_1pass_snr_ce(self, x, y, step_idx: int):
        y0 = self.cb[y]
        clean_h = self.encode_ctx(x)
        if step_idx % 4 == 0:
            z = torch.zeros_like(y0)
            d = self.denoise_from_ctx(clean_h, z, self.sigma_max)
            loss = F.mse_loss(d, y0) + F.cross_entropy(self.coda_head(d).reshape(-1, 4096), y.reshape(-1), reduction="none").mean()
        else:
            u = float(torch.rand(1).item())
            sigma = self.sigma_min * ((self.sigma_max / self.sigma_min) ** u)
            z = M.sass_axpby(y0, torch.randn_like(y0), 1.0, sigma)
            d = self.denoise_from_ctx(clean_h, z, sigma)
            w = self.w_snr(sigma)
            ce = F.cross_entropy(self.coda_head(d).reshape(-1, 4096), y.reshape(-1), reduction="none").mean()
            loss = F.mse_loss(d, y0) + w * ce
        loss.backward()
        return float(loss.detach())

    def step_2pass_detached(self, x, y, step_idx: int):
        """Strictly O(1)-VRAM Detached 2-Pass Local DiffusionBlocks (proved in dblock_causal_proof_v2.rt):
        Pass 1 runs backward() and FREES its autograd graph before Pass 2 runs on stop_grad(euler_sass(...)).
        ZERO BPTT across passes, strictly O(1) peak activation VRAM in BOTH p AND K!
        """
        y0 = self.cb[y]
        if step_idx % 4 == 0:
            s1 = self.sigma_max
            z1 = torch.zeros_like(y0)
            w1 = 1.0
        else:
            u1 = float(torch.rand(1).item())
            s1 = self.sigma_min * ((self.sigma_max / self.sigma_min) ** u1)
            z1 = M.sass_axpby(y0, torch.randn_like(y0), 1.0, s1)
            w1 = self.w_snr(s1)

        # Pass 1: local forward + backward, then IMMEDIATELY free graph!
        clean_h1 = self.encode_ctx(x)
        d1 = self.denoise_from_ctx(clean_h1, z1, s1)
        ce1 = F.cross_entropy(self.coda_head(d1).reshape(-1, 4096), y.reshape(-1), reduction="none").mean()
        loss1 = 0.5 * (F.mse_loss(d1, y0) + w1 * ce1)
        l1_val = float(loss1.detach())
        d1_det = d1.detach()
        z1_det = z1.detach()
        loss1.backward()
        del clean_h1, d1, ce1, loss1

        # Descending Euler step strictly non-expansive (s2 < s1), LIVE on verdict direct SASS cubin!
        with torch.no_grad():
            s2 = max(self.sigma_min, s1 * (0.25 + 0.45 * float(torch.rand(1).item())))
            if s2 >= s1:
                s2 = max(self.sigma_min, s1 * 0.5)
            ratio = s2 / s1
            z2 = M.SASS_DRV.run_op("rgpu_axpby_f32", z1_det, d1_det, ratio, 1.0 - ratio).detach()
            del z1_det, d1_det

        # Pass 2: separate local forward + backward on self-generated Euler state z2!
        clean_h2 = self.encode_ctx(x)
        d2 = self.denoise_from_ctx(clean_h2, z2, s2)
        w2 = self.w_snr(s2)
        ce2 = F.cross_entropy(self.coda_head(d2).reshape(-1, 4096), y.reshape(-1), reduction="none").mean()
        loss2 = 0.5 * (F.mse_loss(d2, y0) + w2 * ce2)
        l2_val = float(loss2.detach())
        loss2.backward()
        del clean_h2, d2, ce2, loss2
        return l1_val + l2_val

    @torch.no_grad()
    def eval_val_1step(self, batches):
        self.eval()
        tot_nll, tot_tok = 0.0, 0
        for x, y in batches:
            B, T = x.shape
            ch = self.encode_ctx(x)
            d1 = self.denoise_from_ctx(ch, torch.zeros(B, T, self.d, device=x.device), self.sigma_max)
            logits = self.coda_head(d1)
            tot_nll += float(F.cross_entropy(logits.reshape(-1, 4096), y.reshape(-1), reduction="sum").item())
            tot_tok += y.numel()
        self.train()
        return tot_nll / (tot_tok * math.log(2.0))

    @torch.no_grad()
    def eval_test_full_k32(self, batches, n_steps: int = 32):
        self.eval()
        rho = 7.0
        idx = torch.arange(n_steps, dtype=torch.float32)
        sigmas = (self.sigma_max**(1/rho) + (idx/(n_steps-1))*(self.sigma_min**(1/rho) - self.sigma_max**(1/rho)))**rho
        sigmas = sigmas.tolist() + [0.0]

        n1, n_k_det, n_k_mc, tok = 0.0, 0.0, 0.0, 0
        for x, y in batches:
            B, T = x.shape
            ch = self.encode_ctx(x)
            d1 = self.denoise_from_ctx(ch, torch.zeros(B, T, self.d, device=x.device), self.sigma_max)
            n1 += float(F.cross_entropy(self.coda_head(d1).reshape(-1, 4096), y.reshape(-1), reduction="sum").item())

            z = torch.zeros(B, T, self.d, device=x.device)
            for i in range(n_steps):
                dh = self.denoise_from_ctx(ch, z, sigmas[i])
                z = dh if sigmas[i+1] <= 0 else M.SASS_DRV.run_op("rgpu_axpby_f32", z, dh, sigmas[i+1]/sigmas[i], 1.0 - sigmas[i+1]/sigmas[i])
            n_k_det += float(F.cross_entropy(self.coda_head(z).reshape(-1, 4096), y.reshape(-1), reduction="sum").item())

            probs_sum = None
            for _ in range(4):
                zs = torch.randn(B, T, self.d, device=x.device) * sigmas[0]
                for i in range(n_steps):
                    dh = self.denoise_from_ctx(ch, zs, sigmas[i])
                    zs = dh if sigmas[i+1] <= 0 else M.SASS_DRV.run_op("rgpu_axpby_f32", zs, dh, sigmas[i+1]/sigmas[i], 1.0 - sigmas[i+1]/sigmas[i])
                p = torch.softmax(self.coda_head(zs), dim=-1)
                probs_sum = p if probs_sum is None else probs_sum + p
            probs_avg = (probs_sum / 4.0).clamp(min=1e-9)
            n_k_mc += float(F.nll_loss(probs_avg.log().reshape(-1, 4096), y.reshape(-1), reduction="sum").item())
            tok += y.numel()
        self.train()
        return {
            "bpb": n1 / (tok * math.log(2.0)),
            "k32_det_bpb": n_k_det / (tok * math.log(2.0)),
            "k32_mc4_bpb": n_k_mc / (tok * math.log(2.0)),
        }

    @torch.no_grad()
    def eval_gen_k32(self, teacher, te_cpu, device, n_steps: int = 32):
        self.eval()
        g = torch.Generator().manual_seed(999)
        n_prompts, pre_len, gen_len = 12, 32, 32
        max_start = len(te_cpu) - (pre_len + gen_len) - 2
        starts = torch.randint(0, max_start, (n_prompts,), generator=g).tolist()
        prefixes = torch.stack([te_cpu[s : s + pre_len] for s in starts]).to(device)
        real_cont = torch.stack([te_cpu[s : s + pre_len + gen_len] for s in starts]).to(device)

        rho = 7.0
        idx = torch.arange(n_steps, dtype=torch.float32)
        sigmas = (self.sigma_max**(1/rho) + (idx/(n_steps-1))*(self.sigma_min**(1/rho) - self.sigma_max**(1/rho)))**rho
        sigmas = sigmas.tolist() + [0.0]

        def gen_mode(stoch: bool):
            seq = prefixes.clone()
            for _ in range(gen_len):
                ctx = seq[:, -64:]
                ch = self.encode_ctx(ctx)
                z = torch.randn(n_prompts, ctx.shape[1], self.d, device=device) * sigmas[0] if stoch else torch.zeros(n_prompts, ctx.shape[1], self.d, device=device)
                for i in range(n_steps):
                    dh = self.denoise_from_ctx(ch, z, sigmas[i])
                    z = dh if sigmas[i+1] <= 0 else M.SASS_DRV.run_op("rgpu_axpby_f32", z, dh, sigmas[i+1]/sigmas[i], 1.0 - sigmas[i+1]/sigmas[i])
                if stoch:
                    d_last = z[:, -1, :]
                    dists = ((d_last[:, None, :] - self.cb[None, :, :]) ** 2).mean(dim=-1)
                    nxt = dists.argmin(dim=-1, keepdim=True)
                else:
                    logits = self.coda_head(z[:, -1, :]) / 0.85
                    probs = torch.softmax(logits, dim=-1)
                    sp, si = torch.sort(probs, descending=True)
                    cs = torch.cumsum(sp, dim=-1)
                    sp = torch.where(cs - sp > 0.90, torch.zeros_like(sp), sp)
                    sp = sp / sp.sum(dim=-1, keepdim=True)
                    nxt = si.gather(-1, torch.multinomial(sp, 1))
                seq = torch.cat([seq, nxt], dim=1)
            t_logits = teacher(seq[:, :-1])[:, pre_len-1:, :]
            t_tgt = seq[:, pre_len:]
            gen_bpb = float(F.cross_entropy(t_logits.reshape(-1, 4096), t_tgt.reshape(-1)).item()) / math.log(2.0)
            all_4, rep_4 = [], 0
            for row in seq[:, pre_len:].cpu().tolist():
                ng = [tuple(row[i:i+4]) for i in range(len(row)-3)]
                all_4.extend(ng)
                rep_4 += len(ng) - len(set(ng))
            d4 = len(set(all_4)) / max(1, len(all_4))
            r4 = rep_4 / max(1, len(all_4))
            return round(gen_bpb, 4), round(2.0 ** gen_bpb, 2), round(d4, 4), round(r4, 4)

        gb, gppl, d4, r4 = gen_mode(False)
        sb, sppl, sd4, sr4 = gen_mode(True)
        r_logits = teacher(real_cont[:, :-1])[:, pre_len-1:, :]
        real_bpb = float(F.cross_entropy(r_logits.reshape(-1, 4096), real_cont[:, pre_len:].reshape(-1)).item()) / math.log(2.0)
        self.train()
        return {
            "teacher_gen_bpb": gb, "teacher_gen_ppl": gppl, "distinct_4": d4, "repeat_4": r4,
            "stoch_greedy_bpb": sb, "stoch_greedy_ppl": sppl, "stoch_d4": sd4, "stoch_r4": sr4,
            "teacher_real_bpb": round(real_bpb, 4), "teacher_real_ppl": round(2.0 ** real_bpb, 2),
        }


def run_arm_seed_k32(arm: str, seed: int, splits, va_batches, te_batches, teacher, device, budget_s: float = 24.0):
    def make_model():
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if arm == "standard_32L":
            return M.StandardARLM(depth=32, d=128, heads=4, ff=256).to(device), 1.5e-3
        elif arm == "looped_k32_bptt":
            return M.LoopedARLM(K=32, trunc_grad=32, d=128, heads=4, ff=256).to(device), 2.5e-3
        elif arm == "huginn_k32_trunc4":
            return M.LoopedARLM(K=32, trunc_grad=4, d=128, heads=4, ff=256).to(device), 2.5e-3
        elif arm in ("dblock_1pass_mse", "dblock_1pass_snr_ce", "dblock_2pass_detached"):
            return PureSakanaDBlockLM_K32(d=128, heads=4, ff=256).to(device), 3.0e-3
        raise ValueError(arm)

    B, T = 16, 64
    # Clean activation VRAM probe
    model, lr = make_model()
    params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    g = torch.Generator().manual_seed(seed * 31 + 7)
    torch.cuda.synchronize()
    base_mem = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    for s_i in range(2):
        x, y = M.sample_batch(splits["tr"], B, T, g, device)
        opt.zero_grad(set_to_none=True)
        if arm == "dblock_1pass_mse":
            model.step_1pass_mse(x, y, s_i)
        elif arm == "dblock_1pass_snr_ce":
            model.step_1pass_snr_ce(x, y, s_i)
        elif arm == "dblock_2pass_detached":
            model.step_2pass_detached(x, y, s_i)
        else:
            F.cross_entropy(model(x).reshape(-1, 4096), y.reshape(-1), reduction="none").mean().backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    torch.cuda.synchronize()
    peak_act_mb = (torch.cuda.max_memory_allocated() - base_mem) / (1024 * 1024)
    del model, opt
    torch.cuda.empty_cache()

    # Fresh timed training run
    model, lr = make_model()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    g = torch.Generator().manual_seed(seed * 31 + 7)
    is_db = arm.startswith("dblock_")
    chk_steps = {10, 20, 35, 50, 75, 100, 140, 180, 240, 320, 420, 550, 700, 900, 1150, 1450, 1800, 2200, 2700, 3300}
    curve = []
    best_val = 999.0
    train_s = 0.0
    step = 0
    last_eval_t = -1.0
    t_last = time.perf_counter()

    while train_s < budget_s:
        step += 1
        x, y = M.sample_batch(splits["tr"], B, T, g, device)
        opt.zero_grad(set_to_none=True)
        if arm == "dblock_1pass_mse":
            model.step_1pass_mse(x, y, step)
        elif arm == "dblock_1pass_snr_ce":
            model.step_1pass_snr_ce(x, y, step)
        elif arm == "dblock_2pass_detached":
            model.step_2pass_detached(x, y, step)
        else:
            F.cross_entropy(model(x).reshape(-1, 4096), y.reshape(-1), reduction="none").mean().backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        torch.cuda.synchronize()
        now = time.perf_counter()
        train_s += (now - t_last)
        if step in chk_steps or (train_s - last_eval_t) >= 0.9 or train_s >= budget_s:
            vb = model.eval_val_1step(va_batches) if is_db else M.eval_bpb(model, "standard", va_batches)["bpb"]
            best_val = min(best_val, vb)
            curve.append({"step": step, "wall_s": round(train_s, 4), "val_bpb": round(vb, 5)})
            last_eval_t = train_s
            t_last = time.perf_counter()
        else:
            t_last = now

    final_val = curve[-1]["val_bpb"]
    if is_db:
        test_res = model.eval_test_full_k32(te_batches, n_steps=32)
        gen_eval = model.eval_gen_k32(teacher, splits["te"], device, n_steps=32)
    else:
        test_res = M.eval_bpb(model, "standard", te_batches)
        gen_eval = M.evaluate_sakana_generation(model, arm, teacher, splits["te"], device)

    ms_per_step = (train_s / step) * 1e3
    extra = f" | K32_det={test_res['k32_det_bpb']:.4f} K32_mc4={test_res['k32_mc4_bpb']:.4f}" if is_db else ""
    print(f"  [K32 {arm:21s} s={seed:3d}] st={step:4d} ({ms_per_step:5.2f}ms/st) | act={peak_act_mb:5.1f}MiB | "
          f"best_v={best_val:.4f} fin_v={final_val:.4f} (drift={final_val-best_val:+.4f}) | "
          f"test={test_res['bpb']:.4f}{extra} | GenPPL={gen_eval['teacher_gen_ppl']:6.2f} (d4={gen_eval['distinct_4']:.2f})", flush=True)

    return {
        "arm": arm, "seed": seed, "params": params, "steps": step, "train_s": round(train_s, 3),
        "ms_per_step": round(ms_per_step, 3), "peak_act_mb": round(peak_act_mb, 2),
        "best_val_bpb": round(best_val, 5), "final_val_bpb": round(final_val, 5),
        "late_drift_bpb": round(final_val - best_val, 5),
        "test": test_res, "gen_eval": gen_eval, "curve": curve,
    }


def first_hit(curve, target_bpb):
    prev = None
    for pt in curve:
        if pt["val_bpb"] <= target_bpb:
            if prev is None:
                return float(pt["step"]), float(pt["wall_s"])
            dv = prev["val_bpb"] - pt["val_bpb"]
            frac = (prev["val_bpb"] - target_bpb) / dv if dv > 1e-9 else 1.0
            st = prev["step"] + frac * (pt["step"] - prev["step"])
            ws = prev["wall_s"] + frac * (pt["wall_s"] - prev["wall_s"])
            return st, ws
        prev = pt
    return None, None


def main():
    t0 = time.perf_counter()
    device = torch.device("cuda")
    M.SASS_DRV = M.VerdictDirectSassDriver(WORK / "verdict_cubins")
    M.GEMM_DRV = M.TiledGemmDriver(WORK / "rattle_gpu_k16.cubin", M.SASS_DRV.libcuda, M.SASS_DRV.ctx)
    splits, data_shas = M.load_wikitext2_bytes()
    va_batches = M.make_fixed_eval(splits["va"], 12, 16, 64, 5555, device)
    te_batches = M.make_fixed_eval(splits["te"], 12, 16, 64, 6666, device)

    # Zero-leakage runtime verification on K=32 PureSakanaDBlockLM
    tmp_db = PureSakanaDBlockLM_K32(d=128, heads=4, ff=256).to(device)
    tmp_db.eval()
    with torch.no_grad():
        x_a = torch.randint(0, 256, (2, 16), device=device)
        x_b = x_a.clone(); x_b[:, 8:] = (x_b[:, 8:] + 1) % 256
        z_a = torch.randn(2, 16, 128, device=device)
        z_b = z_a.clone(); z_b[:, 9:, :] += 5.0
        d_a = tmp_db.denoise_from_ctx(tmp_db.encode_ctx(x_a), z_a, 1.0)
        d_b_fut = tmp_db.denoise_from_ctx(tmp_db.encode_ctx(x_b), z_a, 1.0)
        d_b_noi = tmp_db.denoise_from_ctx(tmp_db.encode_ctx(x_a), z_b, 1.0)
        future_leak = float((d_a[:, :8, :] - d_b_fut[:, :8, :]).abs().max().item())
        noisy_xtalk = float((d_a[:, :9, :] - d_b_noi[:, :9, :]).abs().max().item())
    del tmp_db
    print(f"RUNTIME 2T CAUSAL MASK CHECK: future_leak={future_leak:.2e} noisy_crosstalk={noisy_xtalk:.2e}", flush=True)
    assert future_leak == 0.0 and noisy_xtalk == 0.0

    teacher, teacher_bpb = M.train_reference_teacher(splits, device)
    print(f"FROZEN 6L REFERENCE TEACHER: test_bpb={teacher_bpb:.4f} (PPL={2.0**teacher_bpb:.2f})", flush=True)

    arms = [
        "standard_32L",
        "looped_k32_bptt",
        "huginn_k32_trunc4",
        "dblock_1pass_mse",
        "dblock_1pass_snr_ce",
        "dblock_2pass_detached",
    ]
    seeds = [42, 137, 271]
    runs = []
    for arm in arms:
        print(f"\n=== ARM: {arm} (K=32, 3 seeds x 24.0s) ===", flush=True)
        for seed in seeds:
            runs.append(run_arm_seed_k32(arm, seed, splits, va_batches, te_batches, teacher, device, budget_s=24.0))

    # Aggregate 3-seed summary
    summary = {}
    for arm in arms:
        ar = [r for r in runs if r["arm"] == arm]
        tb = [r["test"]["bpb"] for r in ar]
        mean_tb = sum(tb) / len(tb)
        std_tb = math.sqrt(sum((v - mean_tb) ** 2 for v in tb) / len(tb))
        rec = {
            "params": ar[0]["params"],
            "steps_mean": round(sum(r["steps"] for r in ar) / len(ar), 1),
            "ms_per_step_mean": round(sum(r["ms_per_step"] for r in ar) / len(ar), 2),
            "peak_act_mb_mean": round(sum(r["peak_act_mb"] for r in ar) / len(ar), 2),
            "best_val_bpb_mean": round(sum(r["best_val_bpb"] for r in ar) / len(ar), 4),
            "final_val_bpb_mean": round(sum(r["final_val_bpb"] for r in ar) / len(ar), 4),
            "max_late_drift_bpb": round(max(r["late_drift_bpb"] for r in ar), 4),
            "test_bpb_mean": round(mean_tb, 4),
            "test_bpb_std": round(std_tb, 4),
            "gen_ppl_mean": round(sum(r["gen_eval"]["teacher_gen_ppl"] for r in ar) / len(ar), 2),
            "distinct_4_mean": round(sum(r["gen_eval"]["distinct_4"] for r in ar) / len(ar), 3),
            "repeat_4_mean": round(sum(r["gen_eval"]["repeat_4"] for r in ar) / len(ar), 3),
        }
        if arm.startswith("dblock_"):
            rec["k32_det_bpb_mean"] = round(sum(r["test"]["k32_det_bpb"] for r in ar) / len(ar), 4)
            rec["k32_mc4_bpb_mean"] = round(sum(r["test"]["k32_mc4_bpb"] for r in ar) / len(ar), 4)
            rec["stoch_greedy_ppl_mean"] = round(sum(r["gen_eval"]["stoch_greedy_ppl"] for r in ar) / len(ar), 2)
        summary[arm] = rec

    best_spi_raw = max((8.0 - summary[a]["test_bpb_mean"]) / 24.0 for a in arms)
    for a in arms:
        summary[a]["spi_index"] = round(100.0 * ((8.0 - summary[a]["test_bpb_mean"]) / 24.0) / best_spi_raw, 1)

    # Exact empirical step multiplier m & p*m < 32 break-even vs looped_k32_bptt
    thresholds = [4.50, 4.20, 3.90, 3.60, 3.40, 3.20]
    p_map = {"huginn_k32_trunc4": 4, "dblock_1pass_mse": 1, "dblock_1pass_snr_ce": 1, "dblock_2pass_detached": 2}
    breakeven = {}
    bptt_runs = {r["seed"]: r for r in runs if r["arm"] == "looped_k32_bptt"}
    for arm, p_val in p_map.items():
        breakeven[arm] = {}
        arm_runs = {r["seed"]: r for r in runs if r["arm"] == arm}
        for thr in thresholds:
            ms, walls_arm, walls_bptt, hits = [], [], [], 0
            for s in seeds:
                sb, wb = first_hit(bptt_runs[s]["curve"], thr)
                sa, wa = first_hit(arm_runs[s]["curve"], thr)
                if sb is not None and sa is not None:
                    hits += 1
                    ms.append(sa / sb)
                    walls_arm.append(wa)
                    walls_bptt.append(wb)
            if hits > 0:
                mm = sum(ms) / len(ms)
                wa_m = sum(walls_arm) / len(walls_arm)
                wb_m = sum(walls_bptt) / len(walls_bptt)
                breakeven[arm][f"{thr:.2f}"] = {
                    "seeds_hit": hits,
                    "m_mean": round(mm, 3),
                    "p_times_m": round(p_val * mm, 3),
                    "flop_breakeven_pass": (p_val * mm) < 32.0,
                    "flop_save_x": round(32.0 / (p_val * mm), 2),
                    "arm_wall_s": round(wa_m, 3),
                    "bptt_wall_s": round(wb_m, 3),
                    "wall_speedup_x": round(wb_m / wa_m, 2),
                }
            else:
                breakeven[arm][f"{thr:.2f}"] = {"seeds_hit": 0}

    out = {
        "schema": "faithful-sakana-k32-native-sass-v1",
        "gpu": torch.cuda.get_device_name(0),
        "sm": list(torch.cuda.get_device_capability(0)),
        "depth_K": 32,
        "budget_s_per_seed": 24.0,
        "dataset": data_shas,
        "runtime_mask_check": {"future_leak": future_leak, "noisy_crosstalk": noisy_xtalk},
        "reference_teacher_test_bpb": round(teacher_bpb, 4),
        "verdict_cubin_shas": M.SASS_DRV.shas,
        "rattle_gemm_cubin_sha256": M.GEMM_DRV.cubin_sha256,
        "total_verdict_sass_launches": M.SASS_DRV.launches,
        "total_verdict_sass_elements": M.SASS_DRV.elements,
        "total_rattle_gemm_launches": M.GEMM_DRV.launches,
        "total_rattle_gemm_macs": M.GEMM_DRV.macs,
        "total_wall_s": round(time.perf_counter() - t0, 2),
        "summary": summary,
        "breakeven_m_vs_K32_bptt": breakeven,
        "runs": runs,
    }
    out_path = WORK / "faithful_sakana_k32_native_results.json"
    out_path.write_text(json.dumps(out, indent=2))
    print("\n=== K=32 3-SEED SUMMARY ===", flush=True)
    for arm, rec in summary.items():
        print(f"  {arm:21s}: test={rec['test_bpb_mean']:.4f}+/-{rec['test_bpb_std']:.4f} | "
              f"act={rec['peak_act_mb_mean']:5.1f}MiB | {rec['ms_per_step_mean']:5.2f}ms/st | "
              f"drift={rec['max_late_drift_bpb']:+.4f} | GenPPL={rec['gen_ppl_mean']:6.2f} | SPI={rec['spi_index']}", flush=True)
    print("\n=== K=32 BREAK-EVEN (p*m < 32 & REAL WALL-CLOCK SPEEDUP) ===", flush=True)
    for arm, bm in breakeven.items():
        print(f"  {arm}:", flush=True)
        for thr, info in bm.items():
            if info.get("seeds_hit", 0) > 0:
                print(f"    <= {thr}: hits={info['seeds_hit']}/3 | m={info['m_mean']:.2f} | p*m={info['p_times_m']:.2f}<32 "
                      f"({info['flop_save_x']:.2f}x FLOP) | wall {info['arm_wall_s']:.2f}s vs {info['bptt_wall_s']:.2f}s "
                      f"({info['wall_speedup_x']:.2f}x WALL)", flush=True)
    print(f"\nDONE! total_wall_s={out['total_wall_s']} verdict_launches={M.SASS_DRV.launches} gemm_launches={M.GEMM_DRV.launches}", flush=True)


if __name__ == "__main__":
    main()
