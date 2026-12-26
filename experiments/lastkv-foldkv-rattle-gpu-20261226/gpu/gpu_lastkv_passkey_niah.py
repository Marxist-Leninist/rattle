#!/usr/bin/env python3
"""
Converged RULER-Style 2-Key 4-Digit Passkey NIAH + Zero-Shot vs CPT Transfer on GTX 1650 (FP32):
  - L=4, d=128, 4 heads, inter=344, chunk_size C=32, T=256 = 8 full chunks
  - Shared 0..31 alphabet for BOTH random filler and 4-digit passkeys -> ZERO disjoint-vocab shortcut!
  - Two distinct 4-digit passkeys planted at RANDOM non-overlapping positions inside Chunk 0 (pos 0..29):
      KEY_A (32) d0 d1 d2 d3   and   KEY_B (33) e0 e1 e2 e3
  - Two INDEPENDENT queries (sampled WITH replacement -> ZERO elimination shortcut!):
      * Near query (Chunk 2, pos 74..79 -> predicts d0..d3 at inp[75..78], gap=2 chunks)
      * Far  query (Chunk 7, pos 242..247 -> predicts d0..d3 at inp[243..246], gap=7 chunks, min dist = 214 tokens!)
  - Chance baselines:
      * Per-digit chance = 1/32 = 3.125% (ce = ln(32) = 3.4657)
      * Exact 4-digit passkey chance = 1/32^4 = 0.0001%
  - Matched-compute 5 from-scratch arms (1,000 steps, B=32, FP32, lr=2e-3, 50-step warmup + cosine):
      1. standard     : Full-KV (4*256 = 1,024 slots)
      2. lastkv_reuse : Exact LastKV ReuseKV (256 + 3*32 = 352 boundary slots, 2.91x less KV)
      3. lastkv_share : Exact LastKV ShareKV (256 slots, 4.00x less KV)
      4. swa_w48      : Sliding-Window W=48 (192 slots; 4-layer RF = 188 < 214 -> Far query MATHEMATICALLY UNREACHABLE!)
      5. swa_eq_w88   : Equal-KV Sliding-Window W=88 (352 slots = exact equal KV to lastkv_reuse; 4-layer RF = 348, multi-hop relay!)
  - Transfer from converged Standard Full-KV:
      6. zero_shot_lastkv_reuse & zero_shot_lastkv_share (directly tests lossless drop-in claim)
      7. cpt_400steps_lastkv_reuse & cpt_400steps_lastkv_share (tests Continued Pretraining recovery!)
"""
import copy
import gc
import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT = Path("/workspace/agy-lastkv-eval-20261226/lastkv_gpu_passkey_niah_report.json")

VOCAB = 65  # 0..31 shared filler & passkey digits, 32=KEY_A, 33=KEY_B, 64=QUERY
KEY_A, KEY_B, QUERY_TOK = 32, 33, 64
NEAR_IDX = [75, 76, 77, 78]
FAR_IDX = [243, 244, 245, 246]
ALL_IDX = NEAR_IDX + FAR_IDX


def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps) * w


def build_rope(max_len: int, hd: int, theta: float = 10000.0):
    inv = 1.0 / (theta ** (torch.arange(0, hd, 2, dtype=torch.float32) / hd))
    freqs = torch.outer(torch.arange(max_len, dtype=torch.float32), inv)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos()[None, None, :, :], emb.sin()[None, None, :, :]


def apply_rope(x, cos, sin):
    d2 = x.shape[-1] // 2
    rot = torch.cat([-x[..., d2:], x[..., :d2]], dim=-1)
    return x * cos + rot * sin


class Block(nn.Module):
    def __init__(self, d: int, nh: int, inter: int):
        super().__init__()
        self.d, self.nh, self.hd = d, nh, d // nh
        self.n1 = nn.Parameter(torch.ones(d))
        self.n2 = nn.Parameter(torch.ones(d))
        self.qn = nn.Parameter(torch.ones(self.hd))
        self.kn = nn.Parameter(torch.ones(self.hd))
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.gu = nn.Linear(d, 2 * inter, bias=False)
        self.dn = nn.Linear(inter, d, bias=False)
        self.deep_v_scale = nn.Parameter(torch.ones(nh))
        self.prev_chunk_alphas = nn.Parameter(torch.zeros(nh))

    def proj(self, x, cos, sin):
        B, T, _ = x.shape
        q, k, v = self.qkv(rms_norm(x, self.n1)).chunk(3, dim=-1)
        # Exact Zefan-Cai/LastKV modeling.py L91-92: QK-RMSNorm BEFORE RoPE
        q = rms_norm(q.view(B, T, self.nh, self.hd), self.qn).transpose(1, 2)
        k = rms_norm(k.view(B, T, self.nh, self.hd), self.kn).transpose(1, 2)
        v = v.view(B, T, self.nh, self.hd).transpose(1, 2)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        return q, k, v

    def finish(self, x, attn_out):
        B, T, _ = x.shape
        y = x + self.o(attn_out.transpose(1, 2).reshape(B, T, self.d))
        g, u = self.gu(rms_norm(y, self.n2)).chunk(2, dim=-1)
        return y + self.dn(F.silu(g) * u)


class PasskeyLM(nn.Module):
    def __init__(self, d=128, n_layers=4, nh=4, inter=344, C=32, max_len=256):
        super().__init__()
        self.C = C
        self.embed = nn.Embedding(VOCAB, d)
        self.layers = nn.ModuleList([Block(d, nh, inter) for _ in range(n_layers)])
        self.fn = nn.Parameter(torch.ones(d))
        self.head = nn.Linear(d, VOCAB, bias=False)
        cos, sin = build_rope(max_len, d // nh)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        pos = torch.arange(max_len)
        diff = pos[:, None] - pos[None, :]
        self.register_buffer("swa_w48", (diff >= 0) & (diff < 48), persistent=False)
        self.register_buffer("swa_w88", (diff >= 0) & (diff < 88), persistent=False)
        for ci in range(1, max_len // C + 1):
            pref = ci * C
            qp = torch.arange(C) + pref
            kp = torch.arange(pref + C)
            self.register_buffer(f"cm_{ci}", kp[None, :] <= qp[:, None], persistent=False)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)

    def forward(self, x, mode="standard"):
        B, T = x.shape
        if mode in ("standard", "swa_w48", "swa_eq_w88"):
            h = self.embed(x)
            cos, sin = self.cos[:, :, :T, :], self.sin[:, :, :T, :]
            mask = self.swa_w48[:T, :T] if mode == "swa_w48" else (self.swa_w88[:T, :T] if mode == "swa_eq_w88" else None)
            for ly in self.layers:
                q, k, v = ly.proj(h, cos, sin)
                out = F.scaled_dot_product_attention(q, k, v, is_causal=(mode == "standard"), attn_mask=mask)
                h = ly.finish(h, out)
            return self.head(rms_norm(h, self.fn))

        # Exact Zefan-Cai/LastKV forward
        C = self.C
        dk_list, dv_list = [], []
        prev_kv = None
        outs = []
        for ci, start in enumerate(range(0, T, C)):
            end = min(T, start + C)
            ql = end - start
            h = self.embed(x[:, start:end])
            cos, sin = self.cos[:, :, start:end, :], self.sin[:, :, start:end, :]
            cur_kv = []
            has_d = len(dk_list) > 0
            old_k = torch.cat(dk_list[:-1], dim=2) if len(dk_list) > 1 else None
            old_v = torch.cat(dv_list[:-1], dim=2) if len(dv_list) > 1 else None
            pdk = dk_list[-1] if has_d else None
            pdv = dv_list[-1] if has_d else None
            adk = torch.cat(dk_list, dim=2) if (has_d and mode == "lastkv_share") else None
            adv = torch.cat(dv_list, dim=2) if (has_d and mode == "lastkv_share") else None
            cm = getattr(self, f"cm_{ci}")[:ql, :start + ql] if has_d else None

            for idx, ly in enumerate(self.layers):
                q, k, v = ly.proj(h, cos, sin)
                cur_kv.append((k, v))
                if not has_d:
                    out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                else:
                    sc = ly.deep_v_scale.view(1, -1, 1, 1)
                    if mode == "lastkv_share":
                        fk = torch.cat([adk, k], dim=2)
                        fv = torch.cat([adv * sc, v], dim=2)
                    else:
                        al = ly.prev_chunk_alphas.sigmoid().view(1, -1, 1, 1)
                        pk, pv = prev_kv[idx]
                        bk = al * pdk + (1.0 - al) * pk
                        bv = al * (pdv * sc) + (1.0 - al) * pv
                        if old_k is not None:
                            fk = torch.cat([old_k, bk, k], dim=2)
                            fv = torch.cat([old_v * sc, bv, v], dim=2)
                        else:
                            fk = torch.cat([bk, k], dim=2)
                            fv = torch.cat([bv, v], dim=2)
                    out = F.scaled_dot_product_attention(q, fk, fv, attn_mask=cm)
                h = ly.finish(h, out)
            outs.append(h)
            if ql == C:
                dk_list.append(cur_kv[-1][0])
                dv_list.append(cur_kv[-1][1])
                prev_kv = cur_kv
        return self.head(rms_norm(torch.cat(outs, dim=1), self.fn))


def make_passkey_batch(B: int, T: int = 256, gen=None):
    x = torch.randint(0, 32, (B, T), generator=gen)
    for b in range(B):
        slots = torch.randperm(6, generator=gen)[:2] * 5  # random starts in {0,5,10,15,20,25} inside Chunk 0!
        dA = torch.randint(0, 32, (4,), generator=gen)
        dB = torch.randint(0, 32, (4,), generator=gen)
        pA, pB = int(slots[0].item()), int(slots[1].item())
        x[b, pA] = KEY_A
        x[b, pA + 1 : pA + 5] = dA
        x[b, pB] = KEY_B
        x[b, pB + 1 : pB + 5] = dB
        # Independent draws WITH replacement -> zero elimination shortcut!
        for qstart in (74, 242):
            pick = int(torch.randint(0, 2, (1,), generator=gen).item())
            x[b, qstart] = QUERY_TOK
            x[b, qstart + 1] = KEY_A if pick == 0 else KEY_B
            x[b, qstart + 2 : qstart + 6] = dA if pick == 0 else dB
    return x


@torch.no_grad()
def eval_model(model, mode, test_batches):
    model.eval()
    nd, fd, ne, fe, nseq = 0, 0, 0, 0, 0
    nce, fce = 0.0, 0.0
    for tx in test_batches:
        tx = tx.to(DEVICE)
        lg = model(tx[:, :-1], mode=mode)
        t = tx[:, 1:]
        nhit = (lg[:, NEAR_IDX].argmax(-1) == t[:, NEAR_IDX])
        fhit = (lg[:, FAR_IDX].argmax(-1) == t[:, FAR_IDX])
        nd += int(nhit.sum().item())
        fd += int(fhit.sum().item())
        ne += int(nhit.all(dim=-1).sum().item())
        fe += int(fhit.all(dim=-1).sum().item())
        nce += F.cross_entropy(lg[:, NEAR_IDX].reshape(-1, VOCAB), t[:, NEAR_IDX].reshape(-1), reduction="sum").item()
        fce += F.cross_entropy(lg[:, FAR_IDX].reshape(-1, VOCAB), t[:, FAR_IDX].reshape(-1), reduction="sum").item()
        nseq += tx.shape[0]
    model.train()
    return {
        "near_digit_acc_pct": round(100.0 * nd / (nseq * 4), 2),
        "near_exact4_acc_pct": round(100.0 * ne / nseq, 2),
        "far_gap7_digit_acc_pct": round(100.0 * fd / (nseq * 4), 2),
        "far_gap7_exact4_acc_pct": round(100.0 * fe / nseq, 2),
        "near_ce": round(nce / (nseq * 4), 4),
        "far_ce": round(fce / (nseq * 4), 4),
    }


def train_arm(mode, test_batches, steps=1000, B=32, init_state=None, lr_max=2e-3):
    gc.collect()
    torch.cuda.empty_cache()
    torch.manual_seed(42)
    model = PasskeyLM().to(DEVICE)
    if init_state is not None:
        model.load_state_dict(copy.deepcopy(init_state))
    p2d = [p for p in model.parameters() if p.ndim >= 2]
    p1d = [p for p in model.parameters() if p.ndim < 2]
    opt = torch.optim.AdamW(
        [{"params": p2d, "weight_decay": 0.01}, {"params": p1d, "weight_decay": 0.0}],
        lr=lr_max,
    )
    g_tr = torch.Generator().manual_seed(12345 if init_state is None else 77777)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    curve = []
    eval_pts = sorted(set([250, 500, 750, steps])) if steps >= 750 else sorted(set([100, 200, steps]))
    warm = 50
    for step in range(1, steps + 1):
        x = make_passkey_batch(B, gen=g_tr).to(DEVICE)
        inp, tgt = x[:, :-1], x[:, 1:]
        lr = lr_max * (step / float(warm) if step < warm else 0.5 * (1.0 + math.cos(math.pi * (step - warm) / max(1, steps - warm))))
        for pg in opt.param_groups:
            pg["lr"] = max(lr, 2e-4)
        opt.zero_grad(set_to_none=True)
        logits = model(inp, mode=mode)
        loss = F.cross_entropy(logits[:, ALL_IDX].reshape(-1, VOCAB), tgt[:, ALL_IDX].reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step in eval_pts:
            ev = eval_model(model, mode, test_batches)
            curve.append({"step": step, **ev})
            print(f"  [{mode:12s}] step={step:4d} near={ev['near_digit_acc_pct']:6.2f}% (ex4={ev['near_exact4_acc_pct']:5.1f}%) | far(gap7)={ev['far_gap7_digit_acc_pct']:6.2f}% (ex4={ev['far_gap7_exact4_acc_pct']:5.1f}%) far_ce={ev['far_ce']:.4f}", flush=True)

    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    res = {
        "train_wall_s": round(dt, 2),
        "ms_per_step": round(1000.0 * dt / steps, 2),
        **curve[-1],
        "curve": curve,
    }
    if mode in ("lastkv_reuse", "lastkv_share"):
        res["learned_deep_v_scale"] = [round(float(ly.deep_v_scale.mean().item()), 4) for ly in model.layers]
    if mode == "lastkv_reuse":
        res["learned_prev_chunk_alpha"] = [round(float(ly.prev_chunk_alphas.sigmoid().mean().item()), 4) for ly in model.layers]
    state = copy.deepcopy(model.state_dict()) if mode == "standard" and init_state is None else None
    del model, opt
    return res, state


def main():
    t0 = time.perf_counter()
    print(f"Device: {torch.cuda.get_device_name(0)} | Converged RULER 2-Key 4-Digit Passkey NIAH (T=256, C=32, gap=7)", flush=True)
    g_test = torch.Generator().manual_seed(999999)
    test_batches = [make_passkey_batch(64, gen=g_test) for _ in range(8)]  # 512 unseen seqs = 2,048 far digits

    out = {"from_scratch": {}, "transfer_from_standard": {}}
    std_state = None
    for mode in ("standard", "lastkv_reuse", "lastkv_share", "swa_w48", "swa_eq_w88"):
        res, st = train_arm(mode, test_batches, steps=1000, B=32, lr_max=2e-3)
        out["from_scratch"][mode] = res
        if mode == "standard":
            std_state = st

    # Zero-shot drop-in from converged standard weights
    m_zs = PasskeyLM().to(DEVICE)
    m_zs.load_state_dict(std_state)
    zs_reuse = eval_model(m_zs, "lastkv_reuse", test_batches)
    zs_share = eval_model(m_zs, "lastkv_share", test_batches)
    print(f"  [ZERO-SHOT std->lastkv_reuse] near={zs_reuse['near_digit_acc_pct']}% far={zs_reuse['far_gap7_digit_acc_pct']}% (ex4={zs_reuse['far_gap7_exact4_acc_pct']}%) far_ce={zs_reuse['far_ce']}", flush=True)
    print(f"  [ZERO-SHOT std->lastkv_share] near={zs_share['near_digit_acc_pct']}% far={zs_share['far_gap7_digit_acc_pct']}% (ex4={zs_share['far_gap7_exact4_acc_pct']}%) far_ce={zs_share['far_ce']}", flush=True)
    del m_zs
    out["transfer_from_standard"]["zero_shot_lastkv_reuse"] = zs_reuse
    out["transfer_from_standard"]["zero_shot_lastkv_share"] = zs_share

    # CPT recovery (400 steps from converged Standard weights for BOTH ReuseKV and ShareKV)
    cpt_reuse, _ = train_arm("lastkv_reuse", test_batches, steps=400, B=32, init_state=std_state, lr_max=1.5e-3)
    cpt_share, _ = train_arm("lastkv_share", test_batches, steps=400, B=32, init_state=std_state, lr_max=1.5e-3)
    out["transfer_from_standard"]["cpt_400steps_lastkv_reuse"] = cpt_reuse
    out["transfer_from_standard"]["cpt_400steps_lastkv_share"] = cpt_share

    std_ms = out["from_scratch"]["standard"]["ms_per_step"]
    for m in out["from_scratch"]:
        out["from_scratch"][m]["train_overhead_vs_standard_pct"] = round(100.0 * (out["from_scratch"][m]["ms_per_step"] / std_ms - 1.0), 1)

    report = {
        "schema": "scagi-lastkv-ruler-passkey-niah-v1.0",
        "device": torch.cuda.get_device_name(0),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "config": {
            "n_layers": 4, "d_model": 128, "n_heads": 4, "chunk_size": 32, "seq_len": 256,
            "passkey_keys": 2, "passkey_digits": 4, "shared_alphabet_size": 32,
            "digit_chance_pct": 3.125, "exact4_chance_pct": 0.0001, "digit_chance_ce": round(math.log(32), 4),
            "min_far_distance_tokens": 214, "swa_w48_max_rf": 188, "swa_eq_w88_max_rf": 348,
            "kv_slots_boundary": {"standard": 1024, "lastkv_reuse": 352, "lastkv_share": 256, "swa_w48": 192, "swa_eq_w88": 352},
        },
        **out,
    }
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8", newline="\n")
    print("WROTE:", OUT, flush=True)


if __name__ == "__main__":
    main()
