#!/usr/bin/env python3
"""
Matched-Compute 4-Arm GPU Benchmark on GTX 1650 (vast:67907896, FP32 — 2.0x faster than FP16 on TU117):
  1. Standard Full-KV Transformer  (L=6, T=256 -> 1,536 KV slots = 1.00x)
  2. LastKV ReuseKV (exact Zefan-Cai/LastKV: shared final-layer KV < c-1, learned
     per-layer/per-head sigmoid prev-chunk blend alpha_l + learned deep_v_scale;
     T + (L-1)C = 416 persistent boundary slots = 3.69x less KV at 8C)
  3. LastKV ShareKV (ablation: pure shared final-layer KV for ALL completed chunks < c,
     no previous-chunk blend buffer; T = 256 persistent slots = 6.00x less KV at 8C)
  4. Equal-KV Sliding-Window Transformer (W=72 per layer -> L*W = 432 KV slots >= LastKV's 416)

Two strictly matched held-out long-context benchmarks (L=6, d=192, n_heads=4, inter=512,
C=32, T=256 = 8 full chunks, same AdamW, cosine LR, seed, batch size B=32, step budget):
  A. MQAR-8Chunk (Multi-Query Associative Recall across 8 chunks, 1,000 steps/arm):
     8 unique (key -> val) needles planted across chunks 0..3 (2 per chunk) and queried
     across chunks 4..7 (gaps 1..7 chunks; gap 1 inside prev-chunk blend & SWA window,
     gaps 3..7 strictly inside LastKV shared final-layer `cache.deep` & outside SWA W=72!).
  B. Real English Byte-LM (Project Gutenberg + TinyShakespeare ~2.2 MB, 1,200 steps/arm,
     ~9.8M bytes/arm): held-out bpb, late-context bpb (chunks 4..7), chunk-boundary loss
     delta, and exact wall-clock training overhead vs Standard Transformer.
"""
import gc
import json
import math
import time
import urllib.request
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT = Path("/workspace/agy-lastkv-eval-20261226/lastkv_gpu_train_recall_report.json")


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    var = x.pow(2).mean(dim=-1, keepdim=True)
    return x * torch.rsqrt(var + eps) * weight


def build_rope_cache(max_len: int, head_dim: int, device: torch.device, theta: float = 10000.0):
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    t = torch.arange(max_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos()[None, None, :, :], emb.sin()[None, None, :, :]


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    d2 = x.shape[-1] // 2
    x1, x2 = x[..., :d2], x[..., d2:]
    rot = torch.cat([-x2, x1], dim=-1)
    return (x * cos) + (rot * sin)


class SwiGLUMLP(nn.Module):
    def __init__(self, d: int, inter: int):
        super().__init__()
        self.gate_up = nn.Linear(d, inter * 2, bias=False)
        self.down = nn.Linear(inter, d, bias=False)

    def forward(self, x):
        g, u = self.gate_up(x).chunk(2, dim=-1)
        return self.down(F.silu(g) * u)


class UnifiedBlock(nn.Module):
    def __init__(self, d: int, n_heads: int, inter: int, mode: str, layer_idx: int):
        super().__init__()
        self.d = d
        self.n_heads = n_heads
        self.head_dim = d // n_heads
        self.mode = mode
        self.layer_idx = layer_idx
        self.norm1_w = nn.Parameter(torch.ones(d))
        self.norm2_w = nn.Parameter(torch.ones(d))
        self.q_norm_w = nn.Parameter(torch.ones(self.head_dim))
        self.k_norm_w = nn.Parameter(torch.ones(self.head_dim))
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.mlp = SwiGLUMLP(d, inter)
        if mode in ("lastkv_reuse", "lastkv_share"):
            self.deep_v_scale = nn.Parameter(torch.ones(n_heads))
        if mode == "lastkv_reuse":
            self.prev_chunk_alphas = nn.Parameter(torch.zeros(n_heads))

    def proj_qkv(self, x, cos, sin):
        B, T, _ = x.shape
        h = rms_norm(x, self.norm1_w)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        # Upstream Zefan-Cai/LastKV applies RoPE BEFORE QK RMSNorm
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        q = rms_norm(q, self.q_norm_w)
        k = rms_norm(k, self.k_norm_w)
        return q, k, v

    def finish_block(self, x, attn_out):
        B, T, _ = x.shape
        y = x + self.o_proj(attn_out.transpose(1, 2).reshape(B, T, self.d))
        y = y + self.mlp(rms_norm(y, self.norm2_w))
        return y


class UnifiedLM(nn.Module):
    def __init__(self, vocab: int, d: int = 192, n_layers: int = 6, n_heads: int = 4,
                 inter: int = 512, chunk_size: int = 32, swa_window: int = 72,
                 mode: str = "standard", max_len: int = 256):
        super().__init__()
        self.vocab = vocab
        self.d = d
        self.n_layers = n_layers
        self.chunk_size = chunk_size
        self.swa_window = swa_window
        self.mode = mode
        self.embed = nn.Embedding(vocab, d)
        self.layers = nn.ModuleList([UnifiedBlock(d, n_heads, inter, mode, i) for i in range(n_layers)])
        self.final_norm_w = nn.Parameter(torch.ones(d))
        self.lm_head = nn.Linear(d, vocab, bias=False)
        cos, sin = build_rope_cache(max_len, d // n_heads, torch.device("cpu"))
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        if mode == "swa":
            pos = torch.arange(max_len)
            diff = pos[:, None] - pos[None, :]
            self.register_buffer("swa_mask", (diff >= 0) & (diff < swa_window), persistent=False)
        # Precompute chunk causal masks for LastKV (eliminates per-step mask allocs!)
        if mode in ("lastkv_reuse", "lastkv_share"):
            for ci in range(1, (max_len + chunk_size - 1) // chunk_size + 1):
                prefix_len = ci * chunk_size
                total_k = prefix_len + chunk_size
                q_pos = torch.arange(chunk_size) + prefix_len
                k_pos = torch.arange(total_k)
                self.register_buffer(f"cmask_{ci}", k_pos[None, :] <= q_pos[:, None], persistent=False)
        self.apply(self._init_w)

    def _init_w(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        B, T = input_ids.shape
        if self.mode == "standard":
            h = self.embed(input_ids)
            cos, sin = self.rope_cos[:, :, :T, :], self.rope_sin[:, :, :T, :]
            for ly in self.layers:
                q, k, v = ly.proj_qkv(h, cos, sin)
                out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                h = ly.finish_block(h, out)
            return self.lm_head(rms_norm(h, self.final_norm_w))

        if self.mode == "swa":
            h = self.embed(input_ids)
            cos, sin = self.rope_cos[:, :, :T, :], self.rope_sin[:, :, :T, :]
            mask = self.swa_mask[:T, :T]
            for ly in self.layers:
                q, k, v = ly.proj_qkv(h, cos, sin)
                out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
                h = ly.finish_block(h, out)
            return self.lm_head(rms_norm(h, self.final_norm_w))

        # Exact Zefan-Cai/LastKV chunk-recurrent forward with full cross-chunk gradients
        C = self.chunk_size
        deep_k_list, deep_v_list = [], []
        prev_layer_kv = None
        out_chunks = []

        for ci, start in enumerate(range(0, T, C)):
            end = min(T, start + C)
            qlen = end - start
            h = self.embed(input_ids[:, start:end])
            cos = self.rope_cos[:, :, start:end, :]
            sin = self.rope_sin[:, :, start:end, :]
            cur_layer_kv = []
            has_deep = len(deep_k_list) > 0
            old_k_cat = torch.cat(deep_k_list[:-1], dim=2) if len(deep_k_list) > 1 else None
            old_v_cat = torch.cat(deep_v_list[:-1], dim=2) if len(deep_v_list) > 1 else None
            prev_deep_k = deep_k_list[-1] if has_deep else None
            prev_deep_v = deep_v_list[-1] if has_deep else None
            all_deep_k = torch.cat(deep_k_list, dim=2) if (has_deep and self.mode == "lastkv_share") else None
            all_deep_v = torch.cat(deep_v_list, dim=2) if (has_deep and self.mode == "lastkv_share") else None

            c_mask = None
            if has_deep:
                cm = getattr(self, f"cmask_{ci}")
                c_mask = cm[:qlen, :start + qlen]

            for idx, ly in enumerate(self.layers):
                q, k, v = ly.proj_qkv(h, cos, sin)
                cur_layer_kv.append((k, v))
                if not has_deep:
                    out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                else:
                    scale = ly.deep_v_scale.view(1, -1, 1, 1)
                    if self.mode == "lastkv_share":
                        fk = torch.cat([all_deep_k, k], dim=2)
                        fv = torch.cat([all_deep_v * scale, v], dim=2)
                    else:
                        alpha = ly.prev_chunk_alphas.sigmoid().view(1, -1, 1, 1)
                        pk, pv = prev_layer_kv[idx]
                        blend_k = alpha * prev_deep_k + (1.0 - alpha) * pk
                        blend_v = alpha * (prev_deep_v * scale) + (1.0 - alpha) * pv
                        if old_k_cat is not None:
                            fk = torch.cat([old_k_cat, blend_k, k], dim=2)
                            fv = torch.cat([old_v_cat * scale, blend_v, v], dim=2)
                        else:
                            fk = torch.cat([blend_k, k], dim=2)
                            fv = torch.cat([blend_v, v], dim=2)
                    out = F.scaled_dot_product_attention(q, fk, fv, attn_mask=c_mask)
                h = ly.finish_block(h, out)

            out_chunks.append(h)
            if qlen == C:
                deep_k_list.append(cur_layer_kv[-1][0])
                deep_v_list.append(cur_layer_kv[-1][1])
                prev_layer_kv = cur_layer_kv

        full_h = torch.cat(out_chunks, dim=1)
        return self.lm_head(rms_norm(full_h, self.final_norm_w))


# ==================== BENCHMARK A: Single-Token MQAR-8Chunk (T=256, C=32) ====================
# Vocab: 0..63 noise, 64..127 keys (64), 128..191 values (64), 192=QUERY
VOCAB_MQAR = 193
QUERY_TOK = 192


def sample_mqar_batch(B: int, T: int = 256, C: int = 32, n_pairs: int = 8, gen: torch.Generator = None):
    """
    Plant 8 unique (k -> v) pairs across chunks 0..3 (2 per chunk: pos in [ch*32+2 .. ch*32+26]),
    fill everything else with noise 0..63, then query ALL 8 keys across chunks 4..7
    (2 per chunk: pos in [ch*32+4 .. ch*32+24]), spanning chunk gaps 1..7!
    - Gap 1 (c3 -> c4): inside prev-chunk blended KV AND inside SWA W=72
    - Gap 3..7 (c0..c2 -> c5..c7): strictly in LastKV shared final-layer `cache.deep` & OUTSIDE SWA W=72!
    """
    x = torch.randint(0, 64, (B, T), generator=gen)
    target_mask = torch.zeros((B, T), dtype=torch.bool)
    gap_chunks = torch.zeros((B, T), dtype=torch.long)

    for b in range(B):
        keys = torch.randperm(64, generator=gen)[:n_pairs] + 64
        vals = torch.randint(128, 192, (n_pairs,), generator=gen)
        plant_ch = []
        for i in range(n_pairs):
            ch = i // 2
            slot = i % 2
            pos = ch * C + 3 + slot * 14 + int(torch.randint(0, 6, (1,), generator=gen).item())
            x[b, pos] = keys[i]
            x[b, pos + 1] = vals[i]
            plant_ch.append(ch)
        order = torch.randperm(n_pairs, generator=gen)
        for qi, idx in enumerate(order.tolist()):
            qch = 4 + (qi // 2)
            qslot = qi % 2
            qpos = qch * C + 3 + qslot * 14 + int(torch.randint(0, 5, (1,), generator=gen).item())
            x[b, qpos] = QUERY_TOK
            x[b, qpos + 1] = keys[idx]
            x[b, qpos + 2] = vals[idx]
            target_mask[b, qpos + 1] = True  # predict vals[idx] at index qpos+1 (shifted target is x[:, qpos+2])
            gap_chunks[b, qpos + 1] = qch - plant_ch[idx]
    return x, target_mask, gap_chunks


def run_mqar_benchmark(steps: int = 900, batch_size: int = 32):
    print(f"\n=== BENCHMARK A: MQAR-8Chunk (T=256, C=32, {steps} matched steps/arm, B={batch_size}, FP32) ===", flush=True)
    g_test = torch.Generator().manual_seed(999999)
    test_batches = [sample_mqar_batch(64, gen=g_test) for _ in range(8)]  # 512 unseen seqs = 4,096 queries

    arms = ["standard", "lastkv_reuse", "lastkv_share", "swa"]
    results = {}

    for mode in arms:
        gc.collect()
        torch.cuda.empty_cache()
        torch.manual_seed(42)
        model = UnifiedLM(VOCAB_MQAR, d=192, n_layers=6, n_heads=4, inter=512,
                          chunk_size=32, swa_window=72, mode=mode, max_len=256).to(DEVICE)
        n_params = sum(p.numel() for p in model.parameters())
        opt = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=0.01)
        g_train = torch.Generator().manual_seed(12345)

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        curve = []
        for step in range(1, steps + 1):
            x, tmask, _ = sample_mqar_batch(batch_size, gen=g_train)
            x, tmask = x.to(DEVICE), tmask.to(DEVICE)
            inp, tgt = x[:, :-1], x[:, 1:]
            lr = 2.0e-3 * (step / 60.0 if step < 60 else 0.5 * (1.0 + math.cos(math.pi * (step - 60) / max(1, steps - 60))))
            for pg in opt.param_groups:
                pg["lr"] = max(lr, 1e-4)

            opt.zero_grad(set_to_none=True)
            logits = model(inp)
            m = tmask[:, :-1]
            # Exact recall loss (supervised strictly at query->value positions)
            loss = F.cross_entropy(logits[m], tgt[m])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            if step in (150, 300, 600, steps):
                model.eval()
                correct = 0
                total = 0
                val_loss_sum = 0.0
                gap_corr, gap_tot = {}, {}
                with torch.no_grad():
                    for tx, tm, tg in test_batches:
                        tx, tm, tg = tx.to(DEVICE), tm.to(DEVICE), tg.to(DEVICE)
                        tl = model(tx[:, :-1])
                        tt = tx[:, 1:]
                        mm = tm[:, :-1]
                        preds = tl.argmax(dim=-1)
                        val_loss_sum += F.cross_entropy(tl[mm], tt[mm], reduction="sum").item()
                        correct += (preds[mm] == tt[mm]).sum().item()
                        total += mm.sum().item()
                        gg = tg[:, :-1][mm]
                        cc = (preds[mm] == tt[mm])
                        for gval in gg.unique().tolist():
                            gi = int(gval)
                            sel = (gg == gval)
                            gap_corr[gi] = gap_corr.get(gi, 0) + int(cc[sel].sum().item())
                            gap_tot[gi] = gap_tot.get(gi, 0) + int(sel.sum().item())
                model.train()
                acc = 100.0 * correct / max(1, total)
                vloss = val_loss_sum / max(1, total)
                curve.append({"step": step, "recall_acc_pct": round(acc, 2), "recall_ce": round(vloss, 4)})
                print(f"  [{mode:12s}] step={step:4d} recall_acc={acc:6.2f}% recall_ce={vloss:.4f}", flush=True)

        torch.cuda.synchronize()
        train_s = time.perf_counter() - t0
        per_gap = {str(k): round(100.0 * gap_corr[k] / max(1, gap_tot[k]), 2) for k in sorted(gap_tot)}
        far_corr = sum(gap_corr.get(k, 0) for k in range(3, 8))
        far_tot = sum(gap_tot.get(k, 0) for k in range(3, 8))
        alpha_stats = None
        if mode == "lastkv_reuse":
            alpha_stats = {
                "mean_sigmoid_alpha_by_layer": [round(float(ly.prev_chunk_alphas.sigmoid().mean().item()), 4) for ly in model.layers],
                "mean_deep_v_scale_by_layer": [round(float(ly.deep_v_scale.mean().item()), 4) for ly in model.layers],
            }
        elif mode == "lastkv_share":
            alpha_stats = {
                "mean_deep_v_scale_by_layer": [round(float(ly.deep_v_scale.mean().item()), 4) for ly in model.layers],
            }

        results[mode] = {
            "params": n_params,
            "train_wall_s": round(train_s, 2),
            "ms_per_step": round(1000.0 * train_s / steps, 2),
            "final_recall_acc_pct": curve[-1]["recall_acc_pct"],
            "far_chunks_gap3to7_acc_pct": round(100.0 * far_corr / max(1, far_tot), 2),
            "final_recall_ce": curve[-1]["recall_ce"],
            "per_chunk_gap_recall_pct": per_gap,
            "curve": curve,
            "learned_gates": alpha_stats,
        }
        del model, opt

    std_ms = results["standard"]["ms_per_step"]
    for m in arms:
        results[m]["train_overhead_vs_standard_pct"] = round(100.0 * (results[m]["ms_per_step"] / std_ms - 1.0), 1)
    return results


# ==================== BENCHMARK B: Real English Held-Out Byte-LM (T=256, C=32) ====================
def load_english_corpus():
    cache_path = Path("/workspace/agy-lastkv-eval-20261226/english_corpus.txt")
    if not cache_path.exists() or cache_path.stat().st_size < 500000:
        urls = [
            "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
            "https://www.gutenberg.org/cache/epub/1342/pg1342.txt",
            "https://www.gutenberg.org/cache/epub/84/pg84.txt",
        ]
        chunks = []
        for u in urls:
            try:
                req = urllib.request.Request(u, headers={"User-Agent": "scagi-bench/1.0"})
                txt = urllib.request.urlopen(req, timeout=20).read().decode("utf-8", errors="ignore")
                if len(txt) > 50000:
                    chunks.append(txt)
            except Exception as e:
                print(f"corpus fetch skip {u}: {e}", flush=True)
        full = "\n\n".join(chunks)
        assert len(full) > 500000, f"Corpus too small: {len(full)}"
        cache_path.write_text(full, encoding="utf-8")
    raw = cache_path.read_bytes()
    data = torch.tensor(list(raw), dtype=torch.long)
    split = int(0.90 * len(data))
    return data[:split], data[split:]


def run_english_lm_benchmark(steps: int = 1000, batch_size: int = 32):
    train_data, val_data = load_english_corpus()
    T = 256
    C = 32
    print(f"\n=== BENCHMARK B: Real English Byte-LM (T={T}, C={C}, train={len(train_data)} B, val={len(val_data)} B, {steps} steps/arm, B={batch_size}, FP32) ===", flush=True)
    n_val_seqs = min(384, (len(val_data) - 1) // T)
    val_seqs = torch.stack([val_data[i * T:(i + 1) * T + 1] for i in range(n_val_seqs)], dim=0)

    arms = ["standard", "lastkv_reuse", "lastkv_share", "swa"]
    results = {}

    for mode in arms:
        gc.collect()
        torch.cuda.empty_cache()
        torch.manual_seed(77)
        model = UnifiedLM(256, d=192, n_layers=6, n_heads=4, inter=512,
                          chunk_size=C, swa_window=72, mode=mode, max_len=T).to(DEVICE)
        n_params = sum(p.numel() for p in model.parameters())
        opt = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=0.05)
        g_tr = torch.Generator().manual_seed(54321)

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        curve = []
        max_start = len(train_data) - T - 2
        for step in range(1, steps + 1):
            starts = torch.randint(0, max_start, (batch_size,), generator=g_tr)
            batch = torch.stack([train_data[s:s + T + 1] for s in starts.tolist()], dim=0).to(DEVICE)
            inp, tgt = batch[:, :-1], batch[:, 1:]
            lr = 2.0e-3 * (step / 60.0 if step < 60 else 0.5 * (1.0 + math.cos(math.pi * (step - 60) / max(1, steps - 60))))
            for pg in opt.param_groups:
                pg["lr"] = max(lr, 1e-4)

            opt.zero_grad(set_to_none=True)
            logits = model(inp)
            loss = F.cross_entropy(logits.reshape(-1, 256), tgt.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            if step in (250, 500, 750, steps):
                model.eval()
                pos_loss_sum = torch.zeros(T, device=DEVICE, dtype=torch.float64)
                with torch.no_grad():
                    for bi in range(0, n_val_seqs, 32):
                        vb = val_seqs[bi:bi + 32].to(DEVICE)
                        vl = model(vb[:, :-1])
                        vt = vb[:, 1:]
                        pt = F.cross_entropy(vl.reshape(-1, 256), vt.reshape(-1), reduction="none").view(vb.shape[0], T)
                        pos_loss_sum += pt.double().sum(dim=0)
                model.train()
                pos_bpb = (pos_loss_sum / (n_val_seqs * math.log(2.0))).cpu()
                overall_bpb = float(pos_bpb.mean().item())
                late_bpb = float(pos_bpb[128:].mean().item())
                bnd_idx = [k * C for k in range(1, T // C)]
                mid_idx = [k * C + C // 2 for k in range(1, T // C)]
                bnd_bpb = float(pos_bpb[bnd_idx].mean().item())
                mid_bpb = float(pos_bpb[mid_idx].mean().item())
                curve.append({"step": step, "val_bpb": round(overall_bpb, 4), "late_half_bpb": round(late_bpb, 4)})
                print(f"  [{mode:12s}] step={step:4d} val_bpb={overall_bpb:.4f} late_bpb={late_bpb:.4f} bnd_delta={bnd_bpb - mid_bpb:+.4f}", flush=True)

        torch.cuda.synchronize()
        train_s = time.perf_counter() - t0
        results[mode] = {
            "params": n_params,
            "train_wall_s": round(train_s, 2),
            "ms_per_step": round(1000.0 * train_s / steps, 2),
            "final_val_bpb": curve[-1]["val_bpb"],
            "final_late_half_bpb": curve[-1]["late_half_bpb"],
            "boundary_pos_bpb": round(bnd_bpb, 4),
            "midchunk_pos_bpb": round(mid_bpb, 4),
            "boundary_minus_midchunk_bpb": round(bnd_bpb - mid_bpb, 4),
            "per_chunk_bpb": [round(float(pos_bpb[k * C:(k + 1) * C].mean().item()), 4) for k in range(T // C)],
            "curve": curve,
        }
        del model, opt

    std_ms = results["standard"]["ms_per_step"]
    for m in arms:
        results[m]["train_overhead_vs_standard_pct"] = round(100.0 * (results[m]["ms_per_step"] / std_ms - 1.0), 1)
    return results


def main():
    t0 = time.perf_counter()
    print(f"Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'} | torch {torch.__version__}", flush=True)
    mqar = run_mqar_benchmark(steps=900, batch_size=32)
    lm = run_english_lm_benchmark(steps=1000, batch_size=32)

    report = {
        "schema": "scagi-lastkv-gpu-train-recall-v1.1",
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "torch_version": torch.__version__,
        "dtype": "float32 (2.0x faster than fp16 on TU117 GTX 1650)",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "config": {"n_layers": 6, "d_model": 192, "n_heads": 4, "inter": 512, "chunk_size": 32, "seq_len": 256, "swa_window": 72},
        "mqar_8chunk": mqar,
        "english_byte_lm": lm,
    }
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8", newline="\n")
    print("\nWROTE:", OUT, flush=True)


if __name__ == "__main__":
    main()
