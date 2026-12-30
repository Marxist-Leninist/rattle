#!/usr/bin/env python3
"""Live Jetson AGX Orin SM87 qualification of Rattle v3.1 Kimi MuonClip + Loss-Variance Root Cause Audit."""
import gc, json, math, statistics, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

V3 = Path("/mnt/jetson-ssd/agillm3-700m-looped-pretrain/rattle_ptx_v3")
P = Path("/mnt/jetson-ssd/agillm3-700m-looped-pretrain")
DISTILL = Path("/mnt/jetson-ssd/dory-distill-700m")
sys.path.insert(0, str(V3))
sys.path.insert(0, str(DISTILL))
sys.path.insert(0, str(P / "rattle_ptx_v2"))
sys.path.insert(0, str(P))
import pretrain_agillm3_700m_looped_dblock as v2

from rattle_sm87_v3_driver import RattleSM87V3Driver
from modeling_agillm3_looped import AGILLM3LoopedReasoner, PRELUDE_N, CORE_N, CODA_N

def sys_avail_gb():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / (1024 * 1024)
    return 0.0

def gpu_temp_c():
    for z in sorted(Path("/sys/devices/virtual/thermal").glob("thermal_zone*")):
        if (z / "type").read_text().strip() == "gpu-thermal":
            return round(int((z / "temp").read_text().strip()) / 1000.0, 1)
    return -1.0

assert sys_avail_gb() >= 12.0, f"Low RAM ({sys_avail_gb():.1f} GiB), aborting to protect live trainer"
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
drv = RattleSM87V3Driver(str(V3 / "rattle_sm87_v3_train.sm87.cubin"))

# ===== PART 1: KERNEL PARITY + FULL 24L (144 MATRICES, 420M PARAMS) SPEED BENCH =====
torch.manual_seed(42)
R, C = 4096, 1024
m_ref = torch.randn(R, C, device="cuda", dtype=torch.float32) * 0.02
m_rat = m_ref.clone()
g_bf16 = (torch.randn(R, C, device="cuda", dtype=torch.bfloat16) * 0.05)
beta, alpha = 0.95, 1.0
nsq = torch.zeros(1, device="cuda", dtype=torch.float32)

# Parity 1: momentum + norm_sq
m_ref.mul_(beta).add_(g_bf16.float(), alpha=alpha)
nsq_ref = (m_ref * m_ref).sum()
drv.muon_momentum_norm(m_rat, g_bf16, nsq, beta=beta, alpha=alpha)
torch.cuda.synchronize()
mom_diff = float((m_ref - m_rat).abs().max())
nsq_rel = float((nsq.squeeze() - nsq_ref).abs() / nsq_ref.clamp_min(1e-8))

# Parity 2: RMS-scaled decoupled update
w_ref = torch.randn(R, C, device="cuda", dtype=torch.float32) * 0.03
w_rat = w_ref.clone()
p_ref = w_ref.to(torch.bfloat16)
p_rat = p_ref.clone()
o_bf16 = drv.newton_schulz_5(m_rat, nsq)
lr, wd = 6e-5, 0.05
step_rms = lr * 0.2 * math.sqrt(max(R, C))
wd_mul = 1.0 - lr * wd
w_ref.mul_(wd_mul).add_(o_bf16.float(), alpha=-step_rms)
p_ref.copy_(w_ref)
drv.muon_update_rms_bf16(w_rat, p_rat, o_bf16, wd_mul=wd_mul, step_rms=step_rms)
torch.cuda.synchronize()
upd_w_diff = float((w_ref - w_rat).abs().max())
upd_p_diff = float((p_ref.float() - p_rat.float()).abs().max())

# Parity 3: Per-head QK-Clip (mix of heads <= 100 and > 100)
H, HD = 16, 64
qk_ref = torch.randn(H * HD, 1024, device="cuda", dtype=torch.float32) * 0.04
qk_rat = qk_ref.clone()
qkp_ref = qk_ref.to(torch.bfloat16)
qkp_rat = qkp_ref.clone()
smax = torch.tensor([12.0, 45.0, 100.0, 144.0, 225.0, 88.0, 100.0, 400.0,
                     15.0, 99.9, 100.1, 30.0, 250.0, 60.0, 10.0, 121.0], device="cuda", dtype=torch.float32)
tau = 100.0
factors = (tau / smax.clamp_min(tau)).sqrt()
qk_ref.view(H, HD, 1024).mul_(factors[:, None, None])
qkp_ref.copy_(qk_ref)
drv.qk_clip_head_bf16(qk_rat, qkp_rat, smax, tau=tau, n_heads=H)
torch.cuda.synchronize()
qkc_w_diff = float((qk_ref - qk_rat).abs().max())
qkc_p_diff = float((qkp_ref.float() - qkp_rat.float()).abs().max())
# Also verify untouched heads (smax <= tau) are bit-exact 0.0 diff!
safe_idx = (smax <= tau).nonzero().squeeze(-1)
qkc_safe_diff = float((qk_ref.view(H, HD, 1024)[safe_idx] - qk_rat.view(H, HD, 1024)[safe_idx]).abs().max())

parity = dict(
    mom_max_diff=mom_diff, nsq_rel_err=nsq_rel,
    upd_w_max_diff=upd_w_diff, upd_p_max_diff=upd_p_diff,
    qkc_w_max_diff=qkc_w_diff, qkc_p_max_diff=qkc_p_diff, qkc_safe_identity_diff=qkc_safe_diff,
)
print("[PARITY]", json.dumps(parity))
assert mom_diff < 1e-6 and nsq_rel < 1e-5 and upd_w_diff < 1e-6 and qkc_w_diff < 1e-6 and qkc_safe_diff == 0.0

# Speed benchmark across AGILLM-3 700M 24L hidden matrix shapes (scaled 1-layer * 24 to stay <250 MiB VRAM!)
# Actual per-block hidden 2D matrices: q(1024,1024), k(1024,1024), v(1024,1024), proj(1024,1024), ff0(4096,1024), ff2(1024,4096)
layer_shapes = [(1024, 1024), (1024, 1024), (1024, 1024), (1024, 1024), (4096, 1024), (1024, 4096)]
mats = []
for sh in layer_shapes:
    w = torch.randn(*sh, device="cuda", dtype=torch.float32) * 0.02
    mats.append(dict(
        w=w, p=w.to(torch.bfloat16), g=torch.randn(*sh, device="cuda", dtype=torch.bfloat16) * 0.02,
        m=torch.zeros(*sh, device="cuda", dtype=torch.float32),
        vr=torch.ones(sh[0], device="cuda", dtype=torch.float32) * 1e-4,
        vc=torch.ones(sh[1], device="cuda", dtype=torch.float32) * 1e-4,
        nsq=torch.zeros(1, device="cuda", dtype=torch.float32),
        sh=sh,
    ))
smax_idle = torch.full((16,), 35.0, device="cuda", dtype=torch.float32)

def bench(fn, iters=24):
    fn(); torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return round((time.perf_counter() - t0) * 1000.0, 2) # total ms for 24 layers!

def step_pt_fadamw():
    for d in mats:
        gf = d["g"].float()
        g2 = gf * gf
        d["vr"].mul_(0.95).add_(g2.mean(1), alpha=0.05)
        d["vc"].mul_(0.95).add_(g2.mean(0), alpha=0.05)
        denom = (d["vr"][:, None] * d["vc"][None, :]).sqrt().add_(1e-8)
        d["m"].mul_(0.9).add_(gf, alpha=0.1)
        d["w"].mul_(wd_mul).addcdiv_(d["m"], denom, value=-lr)
        d["p"].copy_(d["w"])

def step_rattle_fadamw():
    for d in mats:
        drv.bf16_g2_row_col_ema(d["vr"], d["vc"], d["g"], 0.95)
        drv.factored_adamw_bf16(d["w"], d["m"], d["p"], d["g"], d["vr"], d["vc"], 0.9, wd_mul, lr, 1e-8)

def step_pt_muonclip():
    for idx, d in enumerate(mats):
        d["m"].mul_(0.95).add_(d["g"].float())
        x = d["m"]
        trans = x.shape[0] > x.shape[1]
        if trans: x = x.t()
        x = (x / (x.norm() + 1e-7)).bfloat16()
        for _ in range(5):
            a = x @ x.t()
            b = torch.addmm(a, a, a, beta=-4.775, alpha=2.0315)
            x = torch.addmm(x, b, x, beta=3.4445)
        o = x.t() if trans else x
        d["w"].mul_(wd_mul).add_(o.float(), alpha=-lr * 0.2 * math.sqrt(max(d["sh"])))
        d["p"].copy_(d["w"])
        if idx < 2:
            fac = (100.0 / smax_idle.clamp_min(100.0)).sqrt()
            d["w"].view(16, 64, -1).mul_(fac[:, None, None])
            d["p"].copy_(d["w"])

def step_rattle_muonclip():
    for idx, d in enumerate(mats):
        drv.muon_momentum_norm(d["m"], d["g"], d["nsq"], beta=0.95, alpha=1.0)
        o = drv.newton_schulz_5(d["m"], d["nsq"])
        drv.muon_update_rms_bf16(d["w"], d["p"], o, wd_mul=wd_mul, step_rms=lr * 0.2 * math.sqrt(max(d["sh"])))
        if idx < 2:
            drv.qk_clip_head_bf16(d["w"], d["p"], smax_idle, tau=100.0, n_heads=16)

t_pt_fa = bench(step_pt_fadamw)
t_rt_fa = bench(step_rattle_fadamw)
t_pt_mu = bench(step_pt_muonclip)
t_rt_mu = bench(step_rattle_muonclip)
speed = dict(
    pytorch_factored_adamw_24L_ms=t_pt_fa,
    rattle_v3_factored_adamw_24L_ms=t_rt_fa,
    pytorch_kimi_muonclip_24L_ms=t_pt_mu,
    rattle_v31_kimi_muonclip_24L_ms=t_rt_mu,
    rattle_muon_vs_pytorch_muon_speedup=round(t_pt_mu / t_rt_mu, 2),
    rattle_fadamw_vs_pytorch_fadamw_speedup=round(t_pt_fa / t_rt_fa, 2),
)
print("[SPEED 24L 144-MATRICES]", json.dumps(speed))

del mats, m_ref, m_rat, g_bf16, w_ref, w_rat, p_ref, p_rat, o_bf16, qk_ref, qk_rat, qkp_ref, qkp_rat
gc.collect(); torch.cuda.empty_cache()

# ===== PART 2: LIVE STEP-5250 700M FROZEN-BATCH VARIANCE & PER-HEAD S_MAX AUDIT =====
print(f"[PART 2 START] avail={sys_avail_gb():.2f} GiB temp={gpu_temp_c()} C", flush=True)
model = AGILLM3LoopedReasoner(
    base_dir=v2.BASE_DIR,
    merged_dir=P / "best_merged_hf",
    enable_lora=False,
    compute_dtype=torch.bfloat16,
    device="cuda",
)
model.eval()
# Read exact live steps 5279..5298 from steps.jsonl & stream/021.u32
steps_map = {}
for line in (P / "rattle_train_v3_20261230/steps.jsonl").read_text().splitlines():
    if line.strip():
        r = json.loads(line)
        steps_map[r["step"]] = r

stream_arr = np.memmap(P / "rattle_train_v3_20261230/stream/021.u32", mode="r", dtype="<u4", shape=(250, 8, 2, 513))
# Step s is at index (s-1) % 250 in shard (s-1)//250 (5251..5500 -> shard 21)
audit_steps = [s for s in range(5279, 5299) if s in steps_map]

head_maxima = torch.full((24, 16), -1e9, device="cuda", dtype=torch.float32)
T_seq = 512
causal_mask = torch.triu(torch.full((1, 1, T_seq, T_seq), float("-inf"), device="cuda"), diagonal=1)

@torch.no_grad()
def forward_k1_and_smax(tok_ids):
    # Forward through all 24 blocks once (exact causal QK^T / sqrt(128) peak capture + AR CE loss)
    x = model.core.emb(tok_ids[:, :-1]).to(torch.bfloat16)
    targets = tok_ids[:, 1:]
    for li, blk in enumerate(model.core.blocks):
        mha = blk.mha
        ln1_x = blk.ln1(x.to(blk.ln1.weight.dtype))
        u_dt = mha.U.dtype
        q = mha._proj_qk(mha.q(ln1_x).to(u_dt))
        k = mha._proj_qk(mha.k(ln1_x).to(u_dt))
        v = mha._reshape_v(mha.v(ln1_x).to(u_dt))
        # Exact attention logits after 1/sqrt(dk) scale
        scale = 1.0 / math.sqrt(q.shape[-1])
        scores = torch.matmul(q, k.transpose(-1, -2)).float() * scale + causal_mask
        # Per-head max over batch, query, valid causal keys
        hmax = scores.amax(dim=(0, 2, 3))
        torch.maximum(head_maxima[li], hmax, out=head_maxima[li])
        probs = F.softmax(scores, dim=-1).to(v.dtype)
        z = torch.matmul(probs, v).transpose(1, 2).reshape(x.shape[0], T_seq, -1)
        x1 = x + mha.proj(z.to(mha.proj.weight.dtype)).to(x.dtype)
        x = x1 + blk.ff(blk.ln2(x1.to(blk.ln2.weight.dtype))).to(x.dtype)
    h = model.core.ln(x.to(model.core.ln.weight.dtype))
    # Per-sequence exact CE loss
    seq_losses = []
    for bi in range(h.shape[0]):
        logits = model.ar_logits(h[bi:bi+1]).float()[0]
        seq_losses.append(float(F.cross_entropy(logits, targets[bi])))
    return seq_losses

frozen_step_losses = []
live_step_losses = []
all_seq_losses = []
for s in audit_steps:
    idx = (s - 1) % 250
    batch = torch.from_numpy(stream_arr[idx].astype(np.int64)).cuda() # (8, 2, 513)
    s_losses = []
    for mb in range(8):
        s_losses.extend(forward_k1_and_smax(batch[mb]))
    frozen_step_losses.append(statistics.mean(s_losses))
    live_step_losses.append(steps_map[s]["loss"])
    all_seq_losses.extend(s_losses)

# Compare serial 16-seq grouping vs stratified (stride-interleaved across the 20 steps!)
n_st = len(audit_steps)
strat_step_losses = [statistics.mean(all_seq_losses[i::n_st]) for i in range(n_st)]

hm_cpu = head_maxima.cpu()
audit = dict(
    steps_audited=audit_steps,
    n_steps=n_st,
    n_sequences=len(all_seq_losses),
    frozen_vs_live_pearson_r=round(statistics.correlation(frozen_step_losses, live_step_losses), 4),
    live_loss_mean=round(statistics.mean(live_step_losses), 4),
    live_loss_sd=round(statistics.stdev(live_step_losses), 4),
    frozen_serial_loss_mean=round(statistics.mean(frozen_step_losses), 4),
    frozen_serial_loss_sd=round(statistics.stdev(frozen_step_losses), 4),
    frozen_stratified_loss_sd=round(statistics.stdev(strat_step_losses), 4),
    stratified_sd_reduction_pct=round((1.0 - statistics.stdev(strat_step_losses) / statistics.stdev(frozen_step_losses)) * 100.0, 1),
    smax_global_max=round(float(hm_cpu.max()), 3),
    smax_p99=round(float(torch.quantile(hm_cpu.flatten(), 0.99)), 3),
    smax_median=round(float(hm_cpu.median()), 3),
    heads_over_50=int((hm_cpu > 50.0).sum()),
    heads_over_80=int((hm_cpu > 80.0).sum()),
    heads_over_100=int((hm_cpu > 100.0).sum()),
    top5_layer_peaks=[[int(l), round(float(hm_cpu[l].max()), 2)] for l in torch.topk(hm_cpu.max(dim=1).values, 5).indices.tolist()],
    sys_avail_gb=round(sys_avail_gb(), 2),
    gpu_temp_c=gpu_temp_c(),
)
print("[AUDIT STEP-5250 700M]", json.dumps(audit, indent=2))
out = dict(parity=parity, speed_24L=speed, live_700m_audit=audit)
(V3 / "rattle_muon_audit_receipt.json").write_text(json.dumps(out, indent=2))
