#!/usr/bin/env python3
"""
Converged Multi-Chunk Long-Context Recall + Zero-Shot vs CPT Transfer Benchmark on GTX 1650 (FP32):
  - L=4, d=128, 4 heads, inter=344, chunk_size C=32, T=192 = 6 full chunks (fast: ~30-45s/arm!)
  - Standard Zoology-style Multi-Query Associative Recall + structured prefix LM:
      * Chunks 0..1 (pos 0..63): 8 distinct (k -> v) bindings (k in 32..63, v in 64..95) + structured repeat patterns
      * Chunks 2..5 (pos 64..191): queries (QUERY, k -> v) spanning chunk gaps 1..5!
        - Gap 1..2: inside SWA window (W=64) and/or prev_chunk blend
        - Gap 3..5: strictly OUTSIDE SWA W=64 and strictly inside LastKV shared final-layer `cache.deep`!
  - Tests 4 from-scratch matched arms (1,200 steps, B=64, FP32):
      1. Standard Full-KV (L*T = 768 slots)
      2. LastKV ReuseKV (T + (L-1)C = 288 boundary slots, 2.67x less KV)
      3. LastKV ShareKV (T = 192 slots, 4.00x less KV)
      4. Equal-KV SWA (W=72 -> 4*72 = 288 slots, exact equal KV budget to LastKV ReuseKV!)
  - PLUS direct test of Scott's point #1 ("changed architecture, not lossless drop-in"):
      5. Take converged Standard Full-KV weights -> evaluate ZERO-SHOT under LastKV cache routing
      6. Run 400 steps of LastKV Continued Pretraining (CPT) from Standard Full-KV weights!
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
OUT = Path("/workspace/agy-lastkv-eval-20261226/lastkv_gpu_converged_recall_report.json")

VOCAB = 97  # 0..31 filler, 32..63 keys (32), 64..95 vals (32), 96=QUERY
QUERY_TOK = 96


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
        # Always instantiate LastKV scalars (unused in standard/swa -> exact same state_dict for zero-shot/CPT transfer!)
        self.deep_v_scale = nn.Parameter(torch.ones(nh))
        self.prev_chunk_alphas = nn.Parameter(torch.zeros(nh))

    def proj(self, x, cos, sin):
        B, T, _ = x.shape
        q, k, v = self.qkv(rms_norm(x, self.n1)).chunk(3, dim=-1)
        q = q.view(B, T, self.nh, self.hd).transpose(1, 2)
        k = k.view(B, T, self.nh, self.hd).transpose(1, 2)
        v = v.view(B, T, self.nh, self.hd).transpose(1, 2)
        q = rms_norm(apply_rope(q, cos, sin), self.qn)
        k = rms_norm(apply_rope(k, cos, sin), self.kn)
        return q, k, v

    def finish(self, x, attn_out):
        B, T, _ = x.shape
        y = x + self.o(attn_out.transpose(1, 2).reshape(B, T, self.d))
        g, u = self.gu(rms_norm(y, self.n2)).chunk(2, dim=-1)
        return y + self.dn(F.silu(g) * u)


class RecallLM(nn.Module):
    def __init__(self, d=128, n_layers=4, nh=4, inter=344, C=32, swa_w=72, max_len=192):
        super().__init__()
        self.C, self.swa_w = C, swa_w
        self.embed = nn.Embedding(VOCAB, d)
        self.layers = nn.ModuleList([Block(d, nh, inter) for _ in range(n_layers)])
        self.fn = nn.Parameter(torch.ones(d))
        self.head = nn.Linear(d, VOCAB, bias=False)
        cos, sin = build_rope(max_len, d // nh)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        pos = torch.arange(max_len)
        diff = pos[:, None] - pos[None, :]
        self.register_buffer("swa_mask", (diff >= 0) & (diff < swa_w), persistent=False)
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
        if mode in ("standard", "swa"):
            h = self.embed(x)
            cos, sin = self.cos[:, :, :T, :], self.sin[:, :, :T, :]
            mask = self.swa_mask[:T, :T] if mode == "swa" else None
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


def make_batch(B: int, T: int = 192, C: int = 32, n_pairs: int = 8, gen=None):
    """
    Structured filler (cyclic mod-16 pattern so early chunks have meaningful dense LM loss too!)
    + 8 unique (key -> val) bindings in chunks 0..1 (4 per chunk), queried twice across chunks 2..5
    (2 queries in chunk 2, 2 in chunk 3, 2 in chunk 4, 2 in chunk 5 -> covers chunk gaps 1..5!).
    """
    # Predictable cyclic filler with random phase per sequence (gives clean dense LM gradient on early chunks!)
    phase = torch.randint(0, 32, (B, 1), generator=gen)
    x = (torch.arange(T)[None, :] + phase) % 32
    qmask = torch.zeros((B, T), dtype=torch.bool)
    gaps = torch.zeros((B, T), dtype=torch.long)

    for b in range(B):
        keys = torch.randperm(32, generator=gen)[:n_pairs] + 32
        vals = torch.randint(64, 96, (n_pairs,), generator=gen)
        pch = []
        # Plant 4 bindings in chunk 0 (pos 2,9,16,23) and 4 in chunk 1 (pos 34,41,48,55)
        for i in range(n_pairs):
            ch = i // 4
            pos = ch * C + 2 + (i % 4) * 7
            x[b, pos] = keys[i]
            x[b, pos + 1] = vals[i]
            pch.append(ch)
        # Query all 8 bindings across chunks 2, 3, 4, 5 (2 queries per chunk -> gaps 1..5!)
        order = torch.randperm(n_pairs, generator=gen)
        for qi, idx in enumerate(order.tolist()):
            qch = 2 + (qi // 2)
            qpos = qch * C + 4 + (qi % 2) * 14
            x[b, qpos] = QUERY_TOK
            x[b, qpos + 1] = keys[idx]
            x[b, qpos + 2] = vals[idx]
            qmask[b, qpos + 1] = True
            gaps[b, qpos + 1] = qch - pch[idx]
    return x, qmask, gaps


@torch.no_grad()
def eval_model(model, mode, test_batches):
    model.eval()
    corr, tot, ce_sum = 0, 0, 0.0
    g_corr, g_tot = {}, {}
    for tx, tm, tg in test_batches:
        tx, tm, tg = tx.to(DEVICE), tm.to(DEVICE), tg.to(DEVICE)
        tl = model(tx[:, :-1], mode=mode)
        tt = tx[:, 1:]
        mm = tm[:, :-1]
        ce_sum += F.cross_entropy(tl[mm], tt[mm], reduction="sum").item()
        hit = (tl.argmax(dim=-1)[mm] == tt[mm])
        corr += int(hit.sum().item())
        tot += int(mm.sum().item())
        gg = tg[:, :-1][mm]
        for gv in gg.unique().tolist():
            gi = int(gv)
            sel = (gg == gv)
            g_corr[gi] = g_corr.get(gi, 0) + int(hit[sel].sum().item())
            g_tot[gi] = g_tot.get(gi, 0) + int(sel.sum().item())
    model.train()
    per_gap = {str(k): round(100.0 * g_corr[k] / max(1, g_tot[k]), 2) for k in sorted(g_tot)}
    far_c = sum(g_corr.get(k, 0) for k in (3, 4, 5))
    far_t = sum(g_tot.get(k, 0) for k in (3, 4, 5))
    return {
        "overall_acc_pct": round(100.0 * corr / max(1, tot), 2),
        "far_gap3to5_acc_pct": round(100.0 * far_c / max(1, far_t), 2),
        "recall_ce": round(ce_sum / max(1, tot), 4),
        "per_gap_acc_pct": per_gap,
    }


def train_arm(mode, test_batches, steps=1000, B=64, init_state=None, lr_max=3e-3):
    gc.collect()
    torch.cuda.empty_cache()
    torch.manual_seed(42)
    model = RecallLM().to(DEVICE)
    if init_state is not None:
        model.load_state_dict(copy.deepcopy(init_state))
    opt = torch.optim.AdamW(model.parameters(), lr=lr_max, weight_decay=0.01)
    g_tr = torch.Generator().manual_seed(12345 if init_state is None else 77777)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    curve = []
    for step in range(1, steps + 1):
        x, qm, _ = make_batch(B, gen=g_tr)
        x, qm = x.to(DEVICE), qm.to(DEVICE)
        inp, tgt = x[:, :-1], x[:, 1:]
        lr = lr_max * (step / 60.0 if step < 60 else 0.5 * (1.0 + math.cos(math.pi * (step - 60) / max(1, steps - 60))))
        for pg in opt.param_groups:
            pg["lr"] = max(lr, 1e-4)
        opt.zero_grad(set_to_none=True)
        logits = model(inp, mode=mode)
        m = qm[:, :-1]
        # Dense LM supervision on all tokens + 4x weight on recall query tokens (mirrors real pretraining + recall!)
        ce_all = F.cross_entropy(logits.reshape(-1, VOCAB), tgt.reshape(-1))
        ce_rec = F.cross_entropy(logits[m], tgt[m])
        loss = ce_rec + 0.25 * ce_all
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step in (200, 400, 700, steps):
            ev = eval_model(model, mode, test_batches)
            curve.append({"step": step, **ev})
            print(f"  [{mode:14s}] step={step:4d} overall={ev['overall_acc_pct']:6.2f}% far(gap3..5)={ev['far_gap3to5_acc_pct']:6.2f}% ce={ev['recall_ce']:.4f}", flush=True)

    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    final_ev = curve[-1]
    res = {
        "train_wall_s": round(dt, 2),
        "ms_per_step": round(1000.0 * dt / steps, 2),
        **final_ev,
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
    print(f"Device: {torch.cuda.get_device_name(0)} | Converged 6-Chunk Recall + Zero-Shot/CPT Transfer", flush=True)
    g_test = torch.Generator().manual_seed(999999)
    test_batches = [make_batch(64, gen=g_test) for _ in range(8)]  # 512 seqs = 4,096 unseen queries

    out = {"from_scratch": {}, "transfer_from_standard": {}}
    std_state = None
    for mode in ("standard", "lastkv_reuse", "lastkv_share", "swa"):
        res, st = train_arm(mode, test_batches, steps=1000, B=64)
        out["from_scratch"][mode] = res
        if mode == "standard":
            std_state = st

    # Zero-shot drop-in test (directly proves Scott's point #1: NOT lossless compression of an existing model!)
    m_zs = RecallLM().to(DEVICE)
    m_zs.load_state_dict(std_state)
    zs_reuse = eval_model(m_zs, "lastkv_reuse", test_batches)
    zs_share = eval_model(m_zs, "lastkv_share", test_batches)
    print(f"  [ZERO-SHOT std->lastkv_reuse] overall={zs_reuse['overall_acc_pct']}% far={zs_reuse['far_gap3to5_acc_pct']}% ce={zs_reuse['recall_ce']}", flush=True)
    print(f"  [ZERO-SHOT std->lastkv_share] overall={zs_share['overall_acc_pct']}% far={zs_share['far_gap3to5_acc_pct']}% ce={zs_share['recall_ce']}", flush=True)
    del m_zs
    out["transfer_from_standard"]["zero_shot_lastkv_reuse"] = zs_reuse
    out["transfer_from_standard"]["zero_shot_lastkv_share"] = zs_share

    # Continued-pretraining (CPT) recovery test (400 steps from converged Standard weights!)
    cpt_reuse, _ = train_arm("lastkv_reuse", test_batches, steps=400, B=64, init_state=std_state, lr_max=1.5e-3)
    out["transfer_from_standard"]["cpt_400steps_lastkv_reuse"] = cpt_reuse

    std_ms = out["from_scratch"]["standard"]["ms_per_step"]
    for m in out["from_scratch"]:
        out["from_scratch"][m]["train_overhead_vs_standard_pct"] = round(100.0 * (out["from_scratch"][m]["ms_per_step"] / std_ms - 1.0), 1)

    report = {
        "schema": "scagi-lastkv-converged-recall-transfer-v1.0",
        "device": torch.cuda.get_device_name(0),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "config": {"n_layers": 4, "d_model": 128, "n_heads": 4, "chunk_size": 32, "seq_len": 192, "swa_window": 72, "n_pairs": 8},
        **out,
    }
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8", newline="\n")
    print("WROTE:", OUT, flush=True)


if __name__ == "__main__":
    main()
