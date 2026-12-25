"""Exhaustive numerical parity, cross-agent isolation, and speed probe on real RTX 2060 (sm_75)."""
import hashlib
import json
import math
import pathlib
import sys
import time
import torch
import torch.nn.functional as F

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from rattle_shared_kv_engine import RattleSharedKvEngine, quantize_q4_0_torch, dequantize_q4_0_torch


def ref_shared_prefix_attn_fp32(Q, K_pref, V_pref, K_tail, V_tail, tail_lens_list, prefix_len):
    B, H_q, D = Q.shape
    H_kv = K_pref.shape[0]
    R = H_q // H_kv
    scale = 1.0 / math.sqrt(D)
    out = torch.zeros_like(Q)
    kp = K_pref[:, :prefix_len, :].float()
    vp = V_pref[:, :prefix_len, :].float()
    for a in range(B):
        tlen = tail_lens_list[a]
        for g in range(H_kv):
            kt = K_tail[a, g, :tlen, :].float()
            vt = V_tail[a, g, :tlen, :].float()
            K_all = torch.cat([kp[g], kt], dim=0)  # [P+tlen, D]
            V_all = torch.cat([vp[g], vt], dim=0)
            if K_all.shape[0] == 0:
                continue
            for r in range(R):
                qh = Q[a, g * R + r].float()  # [D]
                s = torch.matmul(K_all, qh) * scale
                p = torch.softmax(s, dim=0)
                out[a, g * R + r] = torch.matmul(p, V_all)
    return out


def main():
    torch.manual_seed(20261225)
    eng = RattleSharedKvEngine()
    print(f"Loaded PTX ({eng.ptx_bytes} B, sha256={eng.ptx_sha256[:16]}) on {torch.cuda.get_device_name(0)}")

    parity_cases = []
    # 1. Attention parity across Llama-3.2-3B (D=128,R=3), Qwen3-8B (D=128,R=4), SmolLM2 (D=64,R=3), Llama-1B (D=64,R=4)
    test_configs = [
        # (label, B, H_q, H_kv, D, P, T_cap, tail_lens, chunk, force_m_cta)
        ("d128_r3_b1_p0_t5",       1, 24, 8, 128,    0,  64, [5], 256, None),
        ("d128_r3_b1_p17_t0",      1, 24, 8, 128,   17,  64, [0], 256, None),
        ("d128_r3_b8_p257_het",    8, 24, 8, 128,  257, 128, [0, 1, 3, 7, 16, 33, 64, 127], 256, 32),
        ("d128_r3_b16_p1025_m64", 16, 24, 8, 128, 1025, 128, [0, 1, 2, 4, 7, 9, 15, 16, 17, 31, 32, 33, 48, 63, 64, 99], 256, 64),
        ("d128_r4_b16_p513_m64",  16, 32, 8, 128,  513,  64, [i * 3 for i in range(16)], 256, 64),
        ("d128_r4_b16_p513_m32",  16, 32, 8, 128,  513,  64, [i * 3 for i in range(16)], 256, 32),
        ("d64_r3_b12_p300_het",   12,  9, 3,  64,  300,  64, [0, 1, 5, 8, 12, 16, 20, 25, 31, 32, 45, 63], 256, 64),
        ("d64_r4_b16_p1030_m64",  16, 32, 8,  64, 1030,  64, [i * 4 for i in range(16)], 256, 64),
        ("d64_r4_b8_p1030_m32",    8, 32, 8,  64, 1030,  64, [i * 7 for i in range(8)], 256, 32),
    ]

    for label, B, H_q, H_kv, D, P, T_cap, tlens, chunk, fm in test_configs:
        P_cap = max(P + 16, 64)
        Q = torch.randn(B, H_q, D, device="cuda", dtype=torch.float32) * 0.5
        Kp = (torch.randn(H_kv, P_cap, D, device="cuda", dtype=torch.float32) * 0.5).half()
        Vp = (torch.randn(H_kv, P_cap, D, device="cuda", dtype=torch.float32) * 0.5).half()
        Kt = (torch.randn(B, H_kv, T_cap, D, device="cuda", dtype=torch.float32) * 0.5).half()
        Vt = (torch.randn(B, H_kv, T_cap, D, device="cuda", dtype=torch.float32) * 0.5).half()
        tl_gpu = torch.tensor(tlens, device="cuda", dtype=torch.int32)
        n_parts = ((P + chunk - 1) // chunk if P > 0 else 0) + 1
        po = torch.empty(n_parts, B, H_q, D, device="cuda", dtype=torch.float32)
        pm = torch.empty(n_parts, B, H_q, device="cuda", dtype=torch.float32)
        pz = torch.empty(n_parts, B, H_q, device="cuda", dtype=torch.float32)
        out = torch.empty(B, H_q, D, device="cuda", dtype=torch.float32)

        kp_sha_before = hashlib.sha256(Kp.cpu().numpy().tobytes()).hexdigest()
        eng.shared_prefix_attention(Q, Kp, Vp, Kt, Vt, tl_gpu, P, out, po, pm, pz, chunk_sz=chunk, force_m_cta=fm)
        torch.cuda.synchronize()
        kp_sha_after = hashlib.sha256(Kp.cpu().numpy().tobytes()).hexdigest()
        assert kp_sha_before == kp_sha_after, "Shared prefix mutated!"

        ref = ref_shared_prefix_attn_fp32(Q, Kp, Vp, Kt, Vt, tlens, P)
        max_abs = (out - ref).abs().max().item()
        mean_abs = (out - ref).abs().mean().item()

        # Also check matched naive per-agent kernel
        S_cap = P + T_cap
        Kf = torch.zeros(B, H_kv, S_cap, D, device="cuda", dtype=torch.float16)
        Vf = torch.zeros(B, H_kv, S_cap, D, device="cuda", dtype=torch.float16)
        for a in range(B):
            if P > 0:
                Kf[a, :, :P, :] = Kp[:, :P, :]
                Vf[a, :, :P, :] = Vp[:, :P, :]
            if tlens[a] > 0:
                Kf[a, :, P:P + tlens[a], :] = Kt[a, :, :tlens[a], :]
                Vf[a, :, P:P + tlens[a], :] = Vt[a, :, :tlens[a], :]
        sl_gpu = torch.tensor([P + t for t in tlens], device="cuda", dtype=torch.int32)
        n_chunks_naive = max(1, (P + max(tlens) + chunk - 1) // chunk)
        po2 = torch.empty(n_chunks_naive, B, H_q, D, device="cuda", dtype=torch.float32)
        pm2 = torch.empty(n_chunks_naive, B, H_q, device="cuda", dtype=torch.float32)
        pz2 = torch.empty(n_chunks_naive, B, H_q, device="cuda", dtype=torch.float32)
        out_naive = torch.empty_like(out)
        eng.naive_per_agent_attention(Q, Kf, Vf, sl_gpu, P + max(tlens), out_naive, po2, pm2, pz2, chunk_sz=chunk)
        torch.cuda.synchronize()
        naive_max_abs = (out_naive - ref).abs().max().item()
        shared_vs_naive = (out - out_naive).abs().max().item()

        print(f"  [PASS] {label:24s} shared_vs_ref={max_abs:.2e} naive_vs_ref={naive_max_abs:.2e} shared_vs_naive={shared_vs_naive:.2e}")
        assert max_abs < 5e-5, f"FAIL {label}: {max_abs}"
        assert naive_max_abs < 5e-5, f"FAIL naive {label}: {naive_max_abs}"
        parity_cases.append({"case": label, "shared_max_abs": max_abs, "naive_max_abs": naive_max_abs, "shared_vs_naive": shared_vs_naive})

    # 2. Strict Cross-Agent Isolation Test (mutate agent 5's private tail -> ONLY agent 5 changes; 0.00e+00 diff on all 15 others!)
    B, H_q, H_kv, D, P, T_cap = 16, 24, 8, 128, 512, 64
    Q = torch.randn(B, H_q, D, device="cuda") * 0.5
    Kp = (torch.randn(H_kv, P, D, device="cuda") * 0.5).half()
    Vp = (torch.randn(H_kv, P, D, device="cuda") * 0.5).half()
    Kt = (torch.randn(B, H_kv, T_cap, D, device="cuda") * 0.5).half()
    Vt = (torch.randn(B, H_kv, T_cap, D, device="cuda") * 0.5).half()
    tl = torch.full((B,), 32, device="cuda", dtype=torch.int32)
    po = torch.empty(3, B, H_q, D, device="cuda")
    pm = torch.empty(3, B, H_q, device="cuda")
    pz = torch.empty(3, B, H_q, device="cuda")
    out1 = torch.empty(B, H_q, D, device="cuda")
    out2 = torch.empty(B, H_q, D, device="cuda")
    eng.shared_prefix_attention(Q, Kp, Vp, Kt, Vt, tl, P, out1, po, pm, pz)
    Kt[5].fill_(1.5)
    Vt[5].fill_(-1.5)
    eng.shared_prefix_attention(Q, Kp, Vp, Kt, Vt, tl, P, out2, po, pm, pz)
    torch.cuda.synchronize()
    diff_agent5 = (out2[5] - out1[5]).abs().max().item()
    other_mask = [a for a in range(B) if a != 5]
    diff_others = (out2[other_mask] - out1[other_mask]).abs().max().item()
    print(f"  [ISO ] agent5_changed={diff_agent5:.3e} | other_15_agents_max_diff={diff_others:.3e}")
    assert diff_agent5 > 1e-2 and diff_others == 0.0

    # 3. Support kernels: kv_append_f16, rope_neox, rmsnorm, swiglu, add_inplace
    K_new = torch.randn(B, H_kv, D, device="cuda")
    V_new = torch.randn(B, H_kv, D, device="cuda")
    pos_t = torch.arange(B, device="cuda", dtype=torch.int32)
    eng.kv_append_f16(K_new, V_new, Kt, Vt, pos_t)
    torch.cuda.synchronize()
    for a in range(B):
        assert torch.equal(Kt[a, :, a, :], K_new[a].half())
        assert torch.equal(Vt[a, :, a, :], V_new[a].half())
    print("  [PASS] rgpu_kv_append_f16 bit-exact across all 16 heterogeneous positions")

    # RoPE NeoX
    max_pos = 1024
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, D, 2, device="cuda", dtype=torch.float32) / D))
    t_idx = torch.arange(max_pos, device="cuda", dtype=torch.float32)
    freqs = torch.outer(t_idx, inv_freq)
    cos_t, sin_t = freqs.cos().contiguous(), freqs.sin().contiguous()
    X_rope = torch.randn(B, H_q, D, device="cuda")
    pos_r = torch.tensor([100 + i * 17 for i in range(B)], device="cuda", dtype=torch.int32)
    X_ref = X_rope.clone()
    for a in range(B):
        c, s = cos_t[pos_r[a]], sin_t[pos_r[a]]
        x0, x1 = X_ref[a, :, :D//2].clone(), X_ref[a, :, D//2:].clone()
        X_ref[a, :, :D//2] = x0 * c - x1 * s
        X_ref[a, :, D//2:] = x1 * c + x0 * s
    eng.rope_neox(X_rope, cos_t, sin_t, pos_r)
    torch.cuda.synchronize()
    rope_err = (X_rope - X_ref).abs().max().item()
    print(f"  [PASS] rgpu_rope_neox_multi_agent max_abs={rope_err:.2e}")
    assert rope_err < 1e-6

    # RMSNorm, SwiGLU, Add
    X_rn = torch.randn(16, 3072, device="cuda")
    W_rn = torch.randn(3072, device="cuda")
    Y_rn = torch.empty_like(X_rn)
    eng.rmsnorm(X_rn, W_rn, Y_rn, 1e-5)
    torch.cuda.synchronize()
    Y_rn_ref = X_rn * torch.rsqrt(X_rn.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * W_rn
    rn_err = (Y_rn - Y_rn_ref).abs().max().item()
    print(f"  [PASS] rgpu_rmsnorm_f32 max_abs={rn_err:.2e}")
    assert rn_err < 2e-6

    g_in = torch.randn(16, 8192, device="cuda")
    u_in = torch.randn(16, 8192, device="cuda")
    sw_out = torch.empty_like(g_in)
    eng.swiglu(g_in, u_in, sw_out)
    torch.cuda.synchronize()
    sw_err = (sw_out - F.silu(g_in) * u_in).abs().max().item()
    print(f"  [PASS] rgpu_swiglu_f32 max_abs={sw_err:.2e}")
    assert sw_err < 2e-5

    # Batched FP16 & Q4_0 GEMM (B=1,4,8,16)
    for b in (1, 4, 8, 16):
        Xg = torch.randn(b, 576, device="cuda") * 0.5
        Wf = (torch.randn(1536, 576, device="cuda") * 0.1).half()
        Yg = torch.empty(b, 1536, device="cuda")
        eng.gemm_f16w(Xg, Wf, Yg)
        torch.cuda.synchronize()
        Yref = Xg @ Wf.float().t()
        fe = (Yg - Yref).abs().max().item()
        assert fe < 5e-5, f"f16w gemm fail B={b}: {fe}"

        Wq_cpu = quantize_q4_0_torch(Wf.float())
        Wq = Wq_cpu.cuda()
        Wdq = dequantize_q4_0_torch(Wq_cpu, 576).cuda()
        Yq = torch.empty(b, 1536, device="cuda")
        eng.gemm_q4_0(Xg, Wq, Yq)
        torch.cuda.synchronize()
        Yq_ref = Xg @ Wdq.t()
        qe = (Yq - Yq_ref).abs().max().item()
        assert qe < 5e-5, f"q4_0 gemm fail B={b}: {qe}"
        print(f"  [PASS] gemm B={b:2d}: f16w_err={fe:.2e}  q4_0_err={qe:.2e}")

    # 4. Quick RTX 2060 speed probe on Llama-3.2-3B attention (H_q=24, H_kv=8, D=128, P=3072, T=64)
    print("\n--- Quick Speed Probe: Llama-3.2-3B Attn (H_q=24, H_kv=8, D=128, P=3072, T=64) ---")
    for B in (1, 8, 16):
        H_q, H_kv, D, P, T = 24, 8, 128, 3072, 64
        Q = torch.randn(B, H_q, D, device="cuda")
        Kp = torch.randn(H_kv, P, D, device="cuda", dtype=torch.float16)
        Vp = torch.randn(H_kv, P, D, device="cuda", dtype=torch.float16)
        Kt = torch.randn(B, H_kv, T, D, device="cuda", dtype=torch.float16)
        Vt = torch.randn(B, H_kv, T, D, device="cuda", dtype=torch.float16)
        tl = torch.full((B,), T, device="cuda", dtype=torch.int32)
        chunk = 256
        n_parts = (P + chunk - 1) // chunk + 1
        po = torch.empty(n_parts, B, H_q, D, device="cuda")
        pm = torch.empty(n_parts, B, H_q, device="cuda")
        pz = torch.empty(n_parts, B, H_q, device="cuda")
        out = torch.empty(B, H_q, D, device="cuda")

        # Naive independent KV (duplicated across B agents)
        Kf = torch.randn(B, H_kv, P + T, D, device="cuda", dtype=torch.float16)
        Vf = torch.randn(B, H_kv, P + T, D, device="cuda", dtype=torch.float16)
        sl = torch.full((B,), P + T, device="cuda", dtype=torch.int32)
        n_cn = (P + T + chunk - 1) // chunk
        po2 = torch.empty(n_cn, B, H_q, D, device="cuda")
        pm2 = torch.empty(n_cn, B, H_q, device="cuda")
        pz2 = torch.empty(n_cn, B, H_q, device="cuda")
        out2 = torch.empty_like(out)

        # PyTorch SDPA (duplicated KV expanded to H_q or GQA enable_gqa=True)
        Q_pt = Q.unsqueeze(2).half()  # [B, H_q, 1, D] fp16

        def time_fn(fn, iters=60, warmup=15):
            for _ in range(warmup):
                fn()
            torch.cuda.synchronize()
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            for _ in range(iters):
                fn()
            e.record()
            torch.cuda.synchronize()
            return s.elapsed_time(e) / iters

        t_shared = time_fn(lambda: eng.shared_prefix_attention(Q, Kp, Vp, Kt, Vt, tl, P, out, po, pm, pz, chunk_sz=chunk))
        t_naive = time_fn(lambda: eng.naive_per_agent_attention(Q, Kf, Vf, sl, P + T, out2, po2, pm2, pz2, chunk_sz=chunk))
        t_pt = time_fn(lambda: F.scaled_dot_product_attention(Q_pt, Kf, Vf, enable_gqa=True))
        print(f"  B={B:2d}: Rattle-Shared={t_shared:.3f} ms | Rattle-Naive={t_naive:.3f} ms ({t_naive/t_shared:.2f}x) | PyTorch-SDPA={t_pt:.3f} ms ({t_pt/t_shared:.2f}x)")

    print("ALL_PARITY_AND_ISOLATION_TESTS_PASSED!")


if __name__ == "__main__":
    main()
