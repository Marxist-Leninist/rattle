#!/usr/bin/env python3
"""
Fixed zero-collapse, zero-shortcut Faithful Sakana Appendix C+E.4+E.5 K=16 1-Pass & 2-Pass
DiffusionBlocks runner (3 seeds x 18.0s/seed) merging with the already-verified 3-seed
Standard 16L / Looped K=16 BPTT / Huginn Trunc-4 baselines and Phase 1 verdict SASS report.
"""
import hashlib, json, math, pathlib, sys, time
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/tmp/rgpu_native_v1")
import run_faithful_sakana_k16_native_gpu as M

WORK = pathlib.Path("/tmp/rgpu_native_v1")


class PureSakanaDBlockLM(nn.Module):
    """
    Faithful Sakana Appendix C + E.4 + E.5 Recurrent-Depth DiffusionBlocks:
      - 1-layer causal RoPE Prelude (clean context representation, Huginn-style)
      - 1 shared RoPE Recurrent DiffusionBlock with AdaLN + Rattle-proved 2T causal mask
      - Fixed unit-RMS spherical target codebook (mathematically immune to sphere collapse!)
      - Pure EDM score-matching MSE on noisy inputs z = y0 + sigma*eps (ZERO low-sigma CE shortcut!)
      - Clean high-sigma zero-init (z=0, zero target info) CE + MSE anchoring
      - Every EDM scale/blend & K=16 Euler ODE step runs LIVE on verdict direct sm_75 SASS cubin!
    """
    def __init__(self, d=128, heads=4, ff=256, max_len=128):
        super().__init__()
        self.d = d
        self.sigma_data = 1.0
        self.sigma_min = 0.05
        self.sigma_max = 5.0
        self.tok_ctx = nn.Embedding(256, d)
        g_cb = torch.Generator().manual_seed(12345)
        cb = F.normalize(torch.randn(256, d, generator=g_cb), dim=-1) * math.sqrt(d)
        self.register_buffer("cb", cb)
        self.prelude = M.RoPEBlock(d, heads, ff, use_adaln=False)
        self.t_proj = nn.Sequential(nn.Linear(1, d), nn.SiLU(), nn.Linear(d, d))
        self.noisy_tag = nn.Parameter(torch.zeros(1, 1, d))
        self.block = M.RoPEBlock(d, heads, ff, use_adaln=True)
        self.out_norm = M.RMSNorm(d)
        self.out_proj = M.RattleLinear(d, d, bias=True)
        self.coda_head = M.RattleLinear(d, 256, bias=True)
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

    def loss_1pass(self, x, y, step_idx: int):
        y0 = self.cb[y]
        clean_h = self.encode_ctx(x)
        # 50% pure high-sigma (z=0, zero target info -> clean CE + EDM MSE), 50% log-uniform EDM denoising
        if step_idx % 2 == 0:
            sigma = self.sigma_max
            z = torch.zeros_like(y0)
            d = self.denoise_from_ctx(clean_h, z, sigma)
            return F.mse_loss(d, y0) + F.cross_entropy(self.coda_head(d).reshape(-1, 256), y.reshape(-1))
        else:
            u = float(torch.rand(1).item())
            sigma = self.sigma_min * ((self.sigma_max / self.sigma_min) ** u)
            z = M.sass_axpby(y0, torch.randn_like(y0), 1.0, sigma)
            d = self.denoise_from_ctx(clean_h, z, sigma)
            return F.mse_loss(d, y0)

    def loss_2pass(self, x, y, step_idx: int):
        y0 = self.cb[y]
        clean_h = self.encode_ctx(x)
        if step_idx % 2 == 0:
            s1 = self.sigma_max
            s2 = s1 * (0.25 + 0.45 * float(torch.rand(1).item()))
            z1 = torch.zeros_like(y0)
            d1 = self.denoise_from_ctx(clean_h, z1, s1)
            r = s2 / s1
            z2 = M.sass_axpby(z1, d1, r, 1.0 - r)
            d2 = self.denoise_from_ctx(clean_h, z2, s2)
            l_mse = 0.5 * (F.mse_loss(d1, y0) + F.mse_loss(d2, y0))
            l_ce = 0.5 * (
                F.cross_entropy(self.coda_head(d1).reshape(-1, 256), y.reshape(-1)) +
                F.cross_entropy(self.coda_head(d2).reshape(-1, 256), y.reshape(-1))
            )
            return l_mse + l_ce
        else:
            u1 = 0.35 + 0.65 * float(torch.rand(1).item())
            s1 = self.sigma_min * ((self.sigma_max / self.sigma_min) ** u1)
            s2 = max(self.sigma_min, s1 * (0.25 + 0.45 * float(torch.rand(1).item())))
            z1 = M.sass_axpby(y0, torch.randn_like(y0), 1.0, s1)
            d1 = self.denoise_from_ctx(clean_h, z1, s1)
            r = s2 / s1
            z2 = M.sass_axpby(z1, d1, r, 1.0 - r)
            d2 = self.denoise_from_ctx(clean_h, z2, s2)
            return 0.5 * (F.mse_loss(d1, y0) + F.mse_loss(d2, y0))

    @torch.no_grad()
    def eval_bpb_full(self, batches, do_k16: bool = False):
        self.eval()
        nll1, tot = 0.0, 0
        for x, y in batches:
            ch = self.encode_ctx(x)
            z0 = torch.zeros(x.shape[0], x.shape[1], self.d, device=x.device)
            d1 = self.denoise_from_ctx(ch, z0, self.sigma_max)
            nll1 += F.cross_entropy(self.coda_head(d1).reshape(-1, 256), y.reshape(-1), reduction="sum").item()
            tot += y.numel()
        res = {"bpb": round(nll1 / tot / math.log(2.0), 4)}
        if do_k16:
            rho = 7.0
            idx = torch.arange(16, dtype=torch.float32)
            sigmas = (self.sigma_max**(1/rho) + (idx/15)*(self.sigma_min**(1/rho) - self.sigma_max**(1/rho)))**rho
            sigmas = sigmas.tolist() + [0.0]
            nll16d, nll16_mc4, sub_n = 0.0, 0.0, 0
            for x, y in batches[:4]:
                B, T = x.shape
                ch = self.encode_ctx(x)
                z = torch.zeros(B, T, self.d, device=x.device)
                for i in range(16):
                    dh = self.denoise_from_ctx(ch, z, sigmas[i])
                    z = dh if sigmas[i+1] <= 0 else M.SASS_DRV.run_op("rgpu_axpby_f32", z, dh, sigmas[i+1]/sigmas[i], 1.0 - sigmas[i+1]/sigmas[i])
                nll16d += F.cross_entropy(self.coda_head(z).reshape(-1, 256), y.reshape(-1), reduction="sum").item()
                lps = []
                for _ in range(4):
                    zs = torch.randn(B, T, self.d, device=x.device) * sigmas[0]
                    for i in range(16):
                        dh = self.denoise_from_ctx(ch, zs, sigmas[i])
                        zs = dh if sigmas[i+1] <= 0 else M.SASS_DRV.run_op("rgpu_axpby_f32", zs, dh, sigmas[i+1]/sigmas[i], 1.0 - sigmas[i+1]/sigmas[i])
                    lps.append(F.log_softmax(self.coda_head(zs), dim=-1))
                lse = torch.logsumexp(torch.stack(lps, dim=0), dim=0) - math.log(4.0)
                nll16_mc4 += F.nll_loss(lse.reshape(-1, 256), y.reshape(-1), reduction="sum").item()
                sub_n += y.numel()
            res["k16_euler_det_bpb"] = round(nll16d / sub_n / math.log(2.0), 4)
            res["k16_euler_mc4_bpb"] = round(nll16_mc4 / sub_n / math.log(2.0), 4)
        self.train()
        return res

    @torch.no_grad()
    def eval_gen_k16(self, teacher, te_cpu, device):
        self.eval()
        n_prompts, pre_len, gen_len = 24, 32, 48
        g = torch.Generator().manual_seed(2026)
        starts = torch.randint(0, len(te_cpu) - pre_len - gen_len - 1, (n_prompts,), generator=g)
        prompts = torch.stack([te_cpu[i:i+pre_len] for i in starts]).to(device)
        real_cont = torch.stack([te_cpu[i:i+pre_len+gen_len] for i in starts]).to(device)

        rho = 7.0
        idx = torch.arange(16, dtype=torch.float32)
        sigmas = (self.sigma_max**(1/rho) + (idx/15)*(self.sigma_min**(1/rho) - self.sigma_max**(1/rho)))**rho
        sigmas = sigmas.tolist() + [0.0]

        # Generate with REAL K=16 deterministic/ODE Euler trajectory + top-p=0.90 coda readout
        # AND separately score real K=16 stochastic Euler + greedy nearest-codebook (Sakana Appendix E.4)!
        def gen_rollout(stoch_greedy: bool):
            seq = prompts.clone()
            t0 = time.perf_counter()
            for _ in range(gen_len):
                ctx = seq[:, -64:]
                ch = self.encode_ctx(ctx)
                if stoch_greedy:
                    z = torch.randn(n_prompts, ctx.shape[1], self.d, device=device) * sigmas[0]
                else:
                    z = torch.zeros(n_prompts, ctx.shape[1], self.d, device=device)
                for i in range(16):
                    dh = self.denoise_from_ctx(ch, z, sigmas[i])
                    z = dh if sigmas[i+1] <= 0 else M.SASS_DRV.run_op("rgpu_axpby_f32", z, dh, sigmas[i+1]/sigmas[i], 1.0 - sigmas[i+1]/sigmas[i])
                if stoch_greedy:
                    nxt = self.coda_head(z[:, -1:, :]).argmax(dim=-1)
                else:
                    probs = F.softmax(self.coda_head(z[:, -1, :]), dim=-1)
                    sp, si = torch.sort(probs, descending=True, dim=-1)
                    cdf = torch.cumsum(sp, dim=-1)
                    sp[cdf - sp > 0.90] = 0.0
                    sp = sp / sp.sum(dim=-1, keepdim=True).clamp(min=1e-8)
                    nxt = si.gather(-1, torch.multinomial(sp, 1))
                seq = torch.cat([seq, nxt], dim=1)
            torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) * 1000.0
            t_logits = teacher(seq[:, :-1])[:, pre_len-1:, :]
            gbpb = F.cross_entropy(t_logits.reshape(-1, 256), seq[:, pre_len:].reshape(-1)).item() / math.log(2.0)
            gen_bytes = seq[:, pre_len:].cpu().tolist()
            all_4g, rep_cnt, tot_4g = set(), 0, 0
            for row in gen_bytes:
                seen = set()
                for i in range(len(row) - 3):
                    ng = tuple(row[i:i+4])
                    all_4g.add(ng)
                    if ng in seen:
                        rep_cnt += 1
                    seen.add(ng)
                    tot_4g += 1
            sample = bytes(seq[0].cpu().tolist()).decode("utf-8", errors="replace").replace("\n", "\\n")
            return round(gbpb, 4), round(2.0**gbpb, 2), round(len(all_4g)/max(1, tot_4g), 3), round(rep_cnt/max(1, tot_4g), 3), round(ms, 1), sample[:110]

        gb, gppl, d4, r4, gms, samp = gen_rollout(stoch_greedy=False)
        sb, sppl, sd4, sr4, sms, ssamp = gen_rollout(stoch_greedy=True)
        r_logits = teacher(real_cont[:, :-1])[:, pre_len-1:, :]
        real_bpb = F.cross_entropy(r_logits.reshape(-1, 256), real_cont[:, pre_len:].reshape(-1)).item() / math.log(2.0)
        self.train()
        return {
            "teacher_gen_bpb": gb,
            "teacher_gen_ppl": gppl,
            "distinct_4": d4,
            "repeat_4": r4,
            "gen_ms": gms,
            "sample_0": samp,
            "k16_stoch_greedy_bpb": sb,
            "k16_stoch_greedy_ppl": sppl,
            "k16_stoch_greedy_sample": ssamp,
            "teacher_real_bpb": round(real_bpb, 4),
        }


def verify_zero_leak():
    m = PureSakanaDBlockLM().cuda().eval()
    B, T = 2, 16
    x1 = torch.randint(0, 256, (B, T), device="cuda")
    x2 = x1.clone(); x2[:, 8:] = (x2[:, 8:] + 77) % 256
    z1 = torch.randn(B, T, 128, device="cuda")
    z2 = z1.clone(); z2[:, 8:, :] = torch.randn(B, T-8, 128, device="cuda")
    with torch.no_grad():
        d1 = m.denoise_from_ctx(m.encode_ctx(x1), z1, 1.5)
        d2 = m.denoise_from_ctx(m.encode_ctx(x2), z2, 1.5)
        fl = (d1[:, :8, :] - d2[:, :8, :]).abs().max().item()
        z3 = z1.clone(); z3[:, 4, :] = torch.randn(B, 128, device="cuda")
        d3 = m.denoise_from_ctx(m.encode_ctx(x1), z3, 1.5)
        cl = (d1[:, 5, :] - d3[:, 5, :]).abs().max().item()
    print(f"  [PURE SAKANA ZERO-LEAK CHECK] future_leak={fl:.2e} noisy_crosstalk={cl:.2e}")
    assert fl == 0.0 and cl == 0.0
    del m; torch.cuda.empty_cache()


def main():
    t0_all = time.perf_counter()
    device = torch.device("cuda")
    M.SASS_DRV = M.VerdictDirectSassDriver(WORK / "verdict_cubins")
    M.GEMM_DRV = M.TiledGemmDriver(WORK / "rattle_gpu_k16.cubin", M.SASS_DRV.libcuda, M.SASS_DRV.ctx)
    verify_zero_leak()

    base = json.loads((WORK / "faithful_sakana_k16_native_results.json").read_text())
    splits, _ = M.load_wikitext2_bytes()
    va = M.make_fixed_eval(splits["va"], 12, 16, 64, 5555, device)
    te = M.make_fixed_eval(splits["te"], 12, 16, 64, 6666, device)
    teacher, teacher_bpb = M.train_reference_teacher(splits, device)

    new_runs = []
    B, T = 16, 64
    budget_s = 18.0
    step_ckpts = {25, 50, 100, 150, 200, 300, 400, 600, 800, 1000, 1400, 1800, 2400}

    print("\n=== FIXED FAITHFUL SAKANA 1-PASS & 2-PASS (3 SEEDS x 18.0s/seed) ===")
    for seed in [101, 102, 103]:
        for arm in ["dblock_1pass", "dblock_2pass"]:
            torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
            m = PureSakanaDBlockLM().to(device)
            opt = torch.optim.AdamW(m.parameters(), lr=3.0e-3, weight_decay=0.01)
            g = torch.Generator().manual_seed(seed * 31 + 7)
            torch.cuda.synchronize()
            base_mem = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            for w in range(2):
                x, y = M.sample_batch(splits["tr"], B, T, g, device)
                opt.zero_grad(set_to_none=True)
                loss = m.loss_1pass(x, y, w) if arm == "dblock_1pass" else m.loss_2pass(x, y, w)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
            torch.cuda.synchronize()
            peak_act_mb = (torch.cuda.max_memory_allocated() - base_mem) / (1024 * 1024)

            # Fresh init after mem probe
            torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
            m = PureSakanaDBlockLM().to(device)
            params = sum(p.numel() for p in m.parameters())
            opt = torch.optim.AdamW(m.parameters(), lr=3.0e-3, weight_decay=0.01)
            g = torch.Generator().manual_seed(seed * 31 + 7)
            curve = []
            train_sec, steps, next_t = 0.0, 0, 2.5
            s0, g0 = M.SASS_DRV.launches, M.GEMM_DRV.launches

            while train_sec < budget_s:
                ts = time.perf_counter()
                x, y = M.sample_batch(splits["tr"], B, T, g, device)
                opt.zero_grad(set_to_none=True)
                loss = m.loss_1pass(x, y, steps) if arm == "dblock_1pass" else m.loss_2pass(x, y, steps)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
                torch.cuda.synchronize()
                train_sec += time.perf_counter() - ts
                steps += 1
                if steps in step_ckpts or train_sec >= next_t:
                    vb = m.eval_bpb_full(va, do_k16=False)["bpb"]
                    curve.append({"step": steps, "sec": round(train_sec, 2), "val_bpb": vb})
                    while train_sec >= next_t:
                        next_t += 2.5

            val_f = m.eval_bpb_full(va, do_k16=True)
            test_f = m.eval_bpb_full(te, do_k16=True)
            curve.append({"step": steps, "sec": round(train_sec, 2), "val_bpb": val_f["bpb"]})
            targets = [4.20, 3.90, 3.60, 3.40]
            cs = {str(t): M.interpolate_crossing(curve, "step", t) for t in targets}
            ct = {str(t): M.interpolate_crossing(curve, "sec", t) for t in targets}
            ge = m.eval_gen_k16(teacher, splits["te"], device)
            spi_raw = (8.0 - test_f["bpb"]) / train_sec
            rec = {
                "arm": arm, "seed": seed, "params": params, "steps": steps, "tokens": steps * B * T,
                "train_sec": round(train_sec, 3), "ms_per_step": round(train_sec * 1000.0 / steps, 2),
                "peak_act_mb": round(peak_act_mb, 2), "val_final": val_f, "test_final": test_f,
                "cross_steps": cs, "cross_secs": ct, "spi_raw": round(spi_raw, 4), "gen_eval": ge,
                "verdict_sass_launches": M.SASS_DRV.launches - s0,
                "rattle_gemm_launches": M.GEMM_DRV.launches - g0,
                "curve": curve,
            }
            new_runs.append(rec)
            print(
                f"  [seed={seed}] {arm:14s} | st={steps:4d} ({rec['ms_per_step']:5.2f}ms/st, act={rec['peak_act_mb']:4.1f}MiB) "
                f"| test={test_f['bpb']:.4f} (K16_det={test_f['k16_euler_det_bpb']:.4f} K16_mc4={test_f['k16_euler_mc4_bpb']:.4f}) "
                f"| GenPPL={ge['teacher_gen_ppl']:5.2f} (stoch={ge['k16_stoch_greedy_ppl']:6.2f}, d4={ge['distinct_4']:.2f}) "
                f"| st@3.90={cs['3.9']} st@3.60={cs['3.6']} st@3.40={cs['3.4']}",
                flush=True,
            )
            del m, opt
            torch.cuda.empty_cache()

    # Merge cleanly with verified AR baselines from base JSON
    merged_runs = [r for r in base["runs"] if r["arm"] not in ("dblock_1pass", "dblock_2pass")] + new_runs
    arms = ["standard_16L", "looped_k16_bptt", "huginn_k16_trunc4", "dblock_1pass", "dblock_2pass"]
    summary = {}
    for arm in arms:
        if arm not in ("dblock_1pass", "dblock_2pass"):
            summary[arm] = dict(base["summary"][arm])
            continue
        ar = [r for r in new_runs if r["arm"] == arm]
        def ms(vals):
            mu = sum(vals) / len(vals)
            return round(mu, 4), round(math.sqrt(sum((x - mu)**2 for x in vals) / len(vals)), 4)
        te_m, te_s = ms([r["test_final"]["bpb"] for r in ar])
        k16d_m, _ = ms([r["test_final"]["k16_euler_det_bpb"] for r in ar])
        k16m_m, _ = ms([r["test_final"]["k16_euler_mc4_bpb"] for r in ar])
        gp_m, gp_s = ms([r["gen_eval"]["teacher_gen_bpb"] for r in ar])
        ppl_m, _ = ms([r["gen_eval"]["teacher_gen_ppl"] for r in ar])
        sppl_m, _ = ms([r["gen_eval"]["k16_stoch_greedy_ppl"] for r in ar])
        d4_m, _ = ms([r["gen_eval"]["distinct_4"] for r in ar])
        r4_m, _ = ms([r["gen_eval"]["repeat_4"] for r in ar])
        spi_m, _ = ms([r["spi_raw"] for r in ar])
        cs_m, ct_m = {}, {}
        for t in ["4.2", "3.9", "3.6", "3.4"]:
            vs = [r["cross_steps"][t] for r in ar if r["cross_steps"][t] is not None]
            vt = [r["cross_secs"][t] for r in ar if r["cross_secs"][t] is not None]
            cs_m[t] = round(sum(vs) / len(vs), 1) if len(vs) == len(ar) else None
            ct_m[t] = round(sum(vt) / len(vt), 2) if len(vt) == len(ar) else None
        summary[arm] = {
            "params": ar[0]["params"],
            "mean_steps": round(sum(r["steps"] for r in ar) / len(ar), 1),
            "mean_ms_per_step": round(sum(r["ms_per_step"] for r in ar) / len(ar), 2),
            "mean_peak_act_mb": round(sum(r["peak_act_mb"] for r in ar) / len(ar), 2),
            "test_bpb_mean": te_m,
            "test_bpb_std": te_s,
            "k16_euler_det_bpb_mean": k16d_m,
            "k16_euler_mc4_bpb_mean": k16m_m,
            "spi_raw_mean": spi_m,
            "teacher_gen_bpb_mean": gp_m,
            "teacher_gen_bpb_std": gp_s,
            "teacher_gen_ppl_mean": round(ppl_m, 2),
            "k16_stoch_greedy_ppl_mean": round(sppl_m, 2),
            "distinct_4_mean": round(d4_m, 3),
            "repeat_4_mean": round(r4_m, 3),
            "cross_steps_mean": cs_m,
            "cross_secs_mean": ct_m,
            "sample_seed101": ar[0]["gen_eval"]["sample_0"],
            "sample_stoch_seed101": ar[0]["gen_eval"]["k16_stoch_greedy_sample"],
        }

    best_spi = max(v["spi_raw_mean"] for v in summary.values())
    for arm in arms:
        summary[arm]["spi_index_norm100"] = round(100.0 * summary[arm]["spi_raw_mean"] / best_spi, 1)

    breakeven = {}
    bptt_cs = summary["looped_k16_bptt"]["cross_steps_mean"]
    bptt_ct = summary["looped_k16_bptt"]["cross_secs_mean"]
    for arm, p_passes in [("huginn_k16_trunc4", 4), ("dblock_1pass", 1), ("dblock_2pass", 2)]:
        breakeven[arm] = {}
        for t in ["4.2", "3.9", "3.6", "3.4"]:
            s_db = summary[arm]["cross_steps_mean"][t]
            t_db = summary[arm]["cross_secs_mean"][t]
            s_bp = bptt_cs[t]
            t_bp = bptt_ct[t]
            if s_db is not None and s_bp is not None and s_bp > 0:
                m_val = round(s_db / s_bp, 2)
                pm = round(p_passes * m_val, 2)
                breakeven[arm][t] = {
                    "arm_steps": s_db,
                    "bptt_steps": s_bp,
                    "arm_sec": t_db,
                    "bptt_sec": t_bp,
                    "wall_speedup_vs_bptt": round(t_bp / t_db, 2) if t_db and t_db > 0 else None,
                    "m": m_val,
                    "p_times_m": pm,
                    "beats_K16_flops": pm < 16.0,
                    "flop_speedup_vs_K16_bptt": round(16.0 / pm, 2),
                }
            else:
                breakeven[arm][t] = {"arm_steps": s_db, "bptt_steps": s_bp, "reached": False}

    out = {
        "gpu": base["gpu"],
        "verdict_sass_hw": base["verdict_sass_hw"],
        "total_verdict_sass_launches": base["total_verdict_sass_launches"] + M.SASS_DRV.launches,
        "total_verdict_sass_elements": base["total_verdict_sass_elements"] + M.SASS_DRV.elements,
        "total_rattle_gemm_launches": base["total_rattle_gemm_launches"] + M.GEMM_DRV.launches,
        "total_rattle_gemm_macs": base["total_rattle_gemm_macs"] + M.GEMM_DRV.macs,
        "dataset": base["dataset"],
        "reference_teacher_test_bpb": teacher_bpb,
        "summary": summary,
        "breakeven_m_vs_K16_bptt": breakeven,
        "runs": merged_runs,
        "dblock_v2_wall_s": round(time.perf_counter() - t0_all, 2),
    }
    (WORK / "faithful_sakana_k16_native_v2_results.json").write_text(json.dumps(out, indent=2))
    print("\n=== FINAL MERGED 5-ARM SUMMARY (3 SEEDS) ===")
    print(json.dumps(summary, indent=2))
    print("\n=== EXACT EMPIRICAL STEP MULTIPLIER m (p*m < K=16 BREAK-EVEN) ===")
    print(json.dumps(breakeven, indent=2))
    print(f"ALL_V2_FIXED_DONE wall={out['dblock_v2_wall_s']}s total_verdict_sass={out['total_verdict_sass_launches']} total_gemm={out['total_rattle_gemm_launches']}")

if __name__ == "__main__":
    main()
