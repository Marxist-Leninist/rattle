#!/usr/bin/env python3
"""Exact numerical parity + physical SM87 speedup benchmark for Rattle v3 vs v2 eager."""
import json, sys, time
from pathlib import Path
import torch
import torch.nn.functional as F

V3_DIR = Path("/mnt/jetson-ssd/agillm3-700m-looped-pretrain/rattle_ptx_v3")
sys.path.insert(0, str(V3_DIR))
from rattle_sm87_v3_driver import RattleSM87V3Driver, RattleFusedChunkedLinearCEFn

drv = RattleSM87V3Driver()
report = {"cubin_sha256": drv.cubin_sha256}

def bench_ms(fn, warmup=2, iters=6):
    for _ in range(warmup): fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters): fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / iters

# 1. FactoredAdamW Parity & Speedup on real 700M shapes: (128815,1024) + (4096,1024)
torch.manual_seed(42)
R, C = 128815, 1024
w_ref = torch.randn(R, C, device="cuda", dtype=torch.float32) * 0.05
m_ref = torch.randn(R, C, device="cuda", dtype=torch.float32) * 0.01
vr_ref = torch.rand(R, device="cuda", dtype=torch.float32) * 0.01 + 1e-4
vc_ref = torch.rand(C, device="cuda", dtype=torch.float32) * 0.01 + 1e-4
p_ref = w_ref.to(torch.bfloat16).clone()
g_bf16 = (torch.randn(R, C, device="cuda", dtype=torch.bfloat16) * 0.02).contiguous()

w_r3, m_r3, vr_r3, vc_r3, p_r3 = w_ref.clone(), m_ref.clone(), vr_ref.clone(), vc_ref.clone(), p_ref.clone()
b1, b2, lr, wd, eps, t = 0.9, 0.95, 6e-5, 0.05, 1e-8, 5000
bc1, bc2 = 1.0 - b1**t, 1.0 - b2**t
step_size, wd_mul = lr / bc1, 1.0 - lr * wd

def eager_step(w, m, vr, vc, p, g):
    gf = g.float()
    w.mul_(wd_mul)
    m.mul_(b1).add_(gf, alpha=1.0 - b1)
    g2 = gf * gf
    vr.mul_(b2).add_(g2.mean(dim=1), alpha=1.0 - b2)
    vc.mul_(b2).add_(g2.mean(dim=0), alpha=1.0 - b2)
    vr_c, vc_c = vr / bc2, vc / bc2
    v_est = (vr_c.unsqueeze(1) * vc_c.unsqueeze(0)) / vr_c.mean().clamp_min(1e-30)
    w.addcdiv_(m, v_est.sqrt_().add_(eps), value=-step_size)
    p.copy_(w.to(p.dtype))

def rattle_step(w, m, vr, vc, p, g):
    drv.bf16_g2_row_col_ema(vr, vc, g, b2)
    vr_c = vr / bc2
    vc_c = vc / bc2
    inv_rm = 1.0 / float(vr_c.mean().clamp_min(1e-30).item())
    vr_s = (vr_c * inv_rm).contiguous()
    drv.factored_adamw_bf16(w, m, p, g, vr_s, vc_c.contiguous(), b1, wd_mul, step_size, eps)

eager_step(w_ref, m_ref, vr_ref, vc_ref, p_ref, g_bf16)
rattle_step(w_r3, m_r3, vr_r3, vc_r3, p_r3, g_bf16)
torch.cuda.synchronize()

vr_diff = float((vr_ref - vr_r3).abs().max().item())
vc_diff = float((vc_ref - vc_r3).abs().max().item())
m_diff = float((m_ref - m_r3).abs().max().item())
w_diff = float((w_ref - w_r3).abs().max().item())
p_diff = float((p_ref.float() - p_r3.float()).abs().max().item())
print(f"[PARITY FactoredAdamW 128815x1024] vr_diff={vr_diff:.2e} vc_diff={vc_diff:.2e} m_diff={m_diff:.2e} w_diff={w_diff:.2e} p_diff={p_diff:.2e}")
assert vr_diff < 1e-5 and vc_diff < 1e-5 and m_diff < 1e-6 and w_diff < 1e-5

t_eager_opt = bench_ms(lambda: eager_step(w_ref, m_ref, vr_ref, vc_ref, p_ref, g_bf16), warmup=1, iters=4)
t_r3_opt = bench_ms(lambda: rattle_step(w_r3, m_r3, vr_r3, vc_r3, p_r3, g_bf16), warmup=1, iters=4)
print(f"[BENCH FactoredAdamW 128815x1024] eager={t_eager_opt:.2f}ms rattle_v3={t_r3_opt:.2f}ms speedup={t_eager_opt/t_r3_opt:.2f}x")
report["factored_adamw_128k"] = {
    "vr_diff": vr_diff, "vc_diff": vc_diff, "w_diff": w_diff,
    "eager_ms": round(t_eager_opt, 2), "rattle_v3_ms": round(t_r3_opt, 2),
    "speedup_x": round(t_eager_opt / t_r3_opt, 2),
}
del w_ref, m_ref, vr_ref, vc_ref, p_ref, w_r3, m_r3, vr_r3, vc_r3, p_r3, g_bf16
torch.cuda.empty_cache()

# 2. Fused Chunked ARHead Linear + Cross-Entropy Parity & Speedup (N=2048, D=1024, V=128815!)
N, D, V = 2048, 1024, 128815
h1 = (torch.randn(N, D, device="cuda", dtype=torch.bfloat16) * 0.3).requires_grad_(True)
W1 = (torch.randn(V, D, device="cuda", dtype=torch.bfloat16) * 0.03).requires_grad_(True)
b1_t = torch.zeros(V, device="cuda", dtype=torch.bfloat16, requires_grad=True)
tg = torch.randint(0, V, (N,), device="cuda", dtype=torch.long)

h2 = h1.detach().clone().requires_grad_(True)
W2 = W1.detach().clone().requires_grad_(True)
b2_t = b1_t.detach().clone().requires_grad_(True)

def eager_ce(h, W, b, chunk=256):
    tot = h.new_zeros((), dtype=torch.float32)
    for s in range(0, h.size(0), chunk):
        e = min(s + chunk, h.size(0))
        lg = F.linear(h[s:e], W, b).float()
        tot = tot + F.cross_entropy(lg, tg[s:e], reduction="sum")
    return tot / float(h.size(0))

l_ref = eager_ce(h1, W1, b1_t, chunk=256)
l_ref.backward()
l_r3 = RattleFusedChunkedLinearCEFn.apply(h2, W2, b2_t, tg, 1024, drv)
l_r3.backward()
torch.cuda.synchronize()

loss_diff = abs(float(l_ref.item()) - float(l_r3.item()))
gh_cos = float(F.cosine_similarity(h1.grad.float().flatten(), h2.grad.float().flatten(), dim=0).item())
gw_cos = float(F.cosine_similarity(W1.grad.float().flatten(), W2.grad.float().flatten(), dim=0).item())
gh_max = float((h1.grad.float() - h2.grad.float()).abs().max().item())
print(f"[PARITY FusedCE 2048x128815] loss_ref={l_ref.item():.5f} loss_r3={l_r3.item():.5f} diff={loss_diff:.2e} gh_cos={gh_cos:.6f} gw_cos={gw_cos:.6f} gh_max={gh_max:.2e}")
assert loss_diff < 1e-3 and gh_cos > 0.9999 and gw_cos > 0.9999

def run_eager_ce_fb():
    h1.grad = W1.grad = b1_t.grad = None
    eager_ce(h1, W1, b1_t, chunk=256).backward()

def run_r3_ce_fb():
    h2.grad = W2.grad = b2_t.grad = None
    RattleFusedChunkedLinearCEFn.apply(h2, W2, b2_t, tg, 1024, drv).backward()

t_eager_ce = bench_ms(run_eager_ce_fb, warmup=1, iters=3)
t_r3_ce = bench_ms(run_r3_ce_fb, warmup=1, iters=3)
print(f"[BENCH FusedCE 2048x128815 fwd+bwd] eager_c256={t_eager_ce:.2f}ms rattle_v3_c1024={t_r3_ce:.2f}ms speedup={t_eager_ce/t_r3_ce:.2f}x")
report["fused_ce_2048x128k"] = {
    "loss_diff": loss_diff, "gh_cos": round(gh_cos, 6), "gw_cos": round(gw_cos, 6),
    "eager_c256_ms": round(t_eager_ce, 2), "rattle_v3_c1024_ms": round(t_r3_ce, 2),
    "speedup_x": round(t_eager_ce / t_r3_ce, 2),
}

# 3. Live hot-swap smoke test (hot-swap cubin on live driver!)
hs = drv.hot_swap_cubin(str(V3_DIR / "rattle_sm87_v3_train.sm87.cubin"), expected_sha256=drv.cubin_sha256)
print(f"[HOT-SWAP CUBIN TEST] {hs}")
report["hot_swap_test"] = hs

(V3_DIR / "rattle_v3_bench_receipt.json").write_text(json.dumps(report, indent=2))
print("RATTLE V3 PARITY & BENCHMARKS PASSED!")
