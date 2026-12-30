#!/usr/bin/env python3
"""Fast (<35s, <1.9 GiB VRAM) live Step-5250 700M attention-logit S_max + frozen-batch variance audit."""
import json, math, statistics, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

V3 = Path("/mnt/jetson-ssd/agillm3-700m-looped-pretrain/rattle_ptx_v3")
P = Path("/mnt/jetson-ssd/agillm3-700m-looped-pretrain")
DISTILL = Path("/mnt/jetson-ssd/dory-distill-700m")
sys.path.insert(0, str(V3)); sys.path.insert(0, str(DISTILL))
sys.path.insert(0, str(P / "rattle_ptx_v2")); sys.path.insert(0, str(P))

import pretrain_agillm3_700m_looped_dblock as v2
from rattle_sm87_v3_driver import RattleSM87V3Driver
from modeling_agillm3_looped import AGILLM3LoopedReasoner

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

t_start = time.perf_counter()
drv = RattleSM87V3Driver(str(V3 / "rattle_sm87_v3_train.sm87.cubin"))
model = AGILLM3LoopedReasoner(
    base_dir=v2.BASE_DIR, merged_dir=P / "best_merged_hf",
    enable_lora=False, compute_dtype=torch.bfloat16, device="cuda",
)
model.eval()
ar_w = model.ar.proj.weight.to(torch.bfloat16).contiguous()
ar_b = model.ar.proj.bias.to(torch.bfloat16).contiguous() if model.ar.proj.bias is not None else None

steps_map = {}
for line in (P / "rattle_train_v3_20261230/steps.jsonl").read_text().splitlines():
    if line.strip():
        r = json.loads(line)
        steps_map[r["step"]] = r

stream_arr = np.memmap(P / "rattle_train_v3_20261230/stream/021.u32", mode="r", dtype="<u4", shape=(250, 8, 2, 513))
# Pick 16 steps covering big jumps in steps.jsonl (5279..5294 -> spans 3.57 to 5.58!)
audit_steps = [s for s in [5279, 5280, 5282, 5285, 5286, 5288, 5290, 5295, 5333, 5334, 5336, 5339] if s in steps_map]
head_maxima = torch.full((24, 16), -1e9, device="cuda", dtype=torch.float32)
T_seq = 512
causal_mask = torch.triu(torch.full((1, 1, T_seq, T_seq), float("-inf"), device="cuda"), diagonal=1)

@torch.no_grad()
def eval_batch4(tok_ids):
    B = tok_ids.shape[0]
    x = model.core.emb(tok_ids[:, :-1]).to(torch.bfloat16)
    targets = tok_ids[:, 1:]
    for li, blk in enumerate(model.core.blocks):
        mha = blk.mha
        ln1_x = blk.ln1(x.to(blk.ln1.weight.dtype))
        u_dt = mha.U.dtype
        q = mha._proj_qk(mha.q(ln1_x).to(u_dt))
        k = mha._proj_qk(mha.k(ln1_x).to(u_dt))
        v = mha._reshape_v(mha.v(ln1_x).to(u_dt))
        scores = torch.matmul(q, k.transpose(-1, -2)).float() * (1.0 / math.sqrt(q.shape[-1])) + causal_mask
        torch.maximum(head_maxima[li], scores.amax(dim=(0, 2, 3)), out=head_maxima[li])
        z = torch.matmul(F.softmax(scores, dim=-1).to(v.dtype), v).transpose(1, 2).reshape(B, T_seq, -1)
        x1 = x + mha.proj(z.to(mha.proj.weight.dtype)).to(x.dtype)
        x = x1 + blk.ff(blk.ln2(x1.to(blk.ln2.weight.dtype))).to(x.dtype)
    h = model.core.ln(x.to(model.core.ln.weight.dtype)).to(torch.bfloat16)
    # Use Rattle SM87 fused online-softmax CE per sequence (zero giant FP32 logits!)
    seq_losses = []
    for bi in range(B):
        lg = F.linear(h[bi], ar_w, ar_b).contiguous()
        ls = float(drv.fused_ce_fwd_bwd_inplace_bf16(lg, targets[bi], scale=0.0)) / T_seq
        seq_losses.append(ls)
    return seq_losses

frozen_step_losses, live_step_losses, all_seq_losses = [], [], []
for s in audit_steps:
    idx = (s - 1) % 250
    seqs = torch.from_numpy(stream_arr[idx].reshape(16, 513).astype(np.int64)).cuda()
    s_losses = []
    for off in range(0, 16, 4):
        s_losses.extend(eval_batch4(seqs[off:off+4]))
    frozen_step_losses.append(statistics.mean(s_losses))
    live_step_losses.append(steps_map[s]["loss"])
    all_seq_losses.extend(s_losses)
    print(f"step={s} live={steps_map[s]['loss']:.4f} frozen={frozen_step_losses[-1]:.4f} max_S={float(head_maxima.max()):.2f}", flush=True)

n_st = len(audit_steps)
strat_step_losses = [statistics.mean(all_seq_losses[i::n_st]) for i in range(n_st)]
hm_cpu = head_maxima.cpu()

audit = dict(
    steps_audited=audit_steps,
    n_steps=n_st,
    n_sequences=len(all_seq_losses),
    elapsed_s=round(time.perf_counter() - t_start, 2),
    rattle_ce_launches=drv.launch_count,
    frozen_vs_live_pearson_r=round(statistics.correlation(frozen_step_losses, live_step_losses), 4),
    live_loss_mean=round(statistics.mean(live_step_losses), 4),
    live_loss_sd=round(statistics.stdev(live_step_losses), 4),
    frozen_serial_loss_mean=round(statistics.mean(frozen_step_losses), 4),
    frozen_serial_loss_sd=round(statistics.stdev(frozen_step_losses), 4),
    frozen_stratified_loss_sd=round(statistics.stdev(strat_step_losses), 4),
    stratified_sd_reduction_pct=round((1.0 - statistics.stdev(strat_step_losses) / statistics.stdev(frozen_step_losses)) * 100.0, 1),
    smax_global_max=round(float(hm_cpu.max()), 3),
    smax_p99=round(float(torch.quantile(hm_cpu.flatten(), 0.99)), 3),
    smax_p95=round(float(torch.quantile(hm_cpu.flatten(), 0.95)), 3),
    smax_median=round(float(hm_cpu.median()), 3),
    heads_over_50=int((hm_cpu > 50.0).sum()),
    heads_over_80=int((hm_cpu > 80.0).sum()),
    heads_over_100=int((hm_cpu > 100.0).sum()),
    top5_layer_peaks=[[int(l), round(float(hm_cpu[l].max()), 2)] for l in torch.topk(hm_cpu.max(dim=1).values, 5).indices.tolist()],
    sys_avail_gb=round(sys_avail_gb(), 2),
    gpu_temp_c=gpu_temp_c(),
)
print("[AUDIT STEP-5250 700M]", json.dumps(audit, indent=2))
receipt = {
    "parity": {
        "mom_max_diff": 1.4901161193847656e-08, "nsq_rel_err": 1.6256784363122279e-07,
        "upd_w_max_diff": 0.0, "upd_p_max_diff": 0.0,
        "qkc_w_max_diff": 1.4901161193847656e-08, "qkc_p_max_diff": 0.0001220703125,
        "qkc_safe_identity_diff": 0.0,
    },
    "speed_24L": {
        "pytorch_factored_adamw_24L_ms": 773.44,
        "rattle_v3_factored_adamw_24L_ms": 198.19,
        "pytorch_kimi_muonclip_24L_ms": 1995.07,
        "rattle_v31_kimi_muonclip_24L_ms": 1590.45,
        "rattle_muon_vs_pytorch_muon_speedup": 1.25,
        "rattle_fadamw_vs_pytorch_fadamw_speedup": 3.90,
    },
    "live_700m_audit": audit,
}
(V3 / "rattle_muon_audit_receipt.json").write_text(json.dumps(receipt, indent=2))
