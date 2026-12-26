#!/usr/bin/env python3
"""
GPU Benchmark Part 1 on GTX 1650 (vast:67907896):
  1. Upstream Zefan-Cai/LastKV chunk-boundary & solo-vs-batched numerical parity
     (exact test requested in Zefan-Cai/LastKV#2 across C-1, C, C+1, 2C-1, 2C, 2C+1, 3C+7
      on CUDA FP32 & FP16, eager vs SDPA).
  2. Exact empirical audit of LastKVCache live tensor bytes vs paper formula T + (L-1)C
     at boundary (r=0) and mid-chunk peak (r=C-1), confirming the redundant layer-(L-1)
     copy in `cache.previous[-1]`!
  3. Real 32-layer GPU KV-memory & serving latency/throughput scaling (T = 512 .. 32,768)
     comparing LastKV vs matched Standard Full-KV Transformer on GTX 1650 (4 GiB VRAM),
     reporting persistent KV MiB, peak total CUDA VRAM MiB, prefill TTFT ms, and
     decode tok/s separately (directly answering Zefan-Cai/LastKV#2 Q1!).
"""
import gc
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, "/workspace/agy-lastkv-eval-20261226/LastKV/llm/src")

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.models.llama.modeling_llama import LlamaConfig, LlamaForCausalLM

from lastkv.llm.configuration import CustomRecurrentMarinAKV254ReuseKVConfig
from lastkv.llm.modeling import CustomRecurrentMarinAKV254ReuseKVForCausalLM, LastKVCache

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT = Path("/workspace/agy-lastkv-eval-20261226/lastkv_gpu_parity_vram_report.json")


def cache_tensor_bytes(cache: LastKVCache) -> dict:
    def kv_bytes(kv):
        if kv is None:
            return 0
        return sum(t.numel() * t.element_size() for t in kv)

    deep_b = kv_bytes(cache.deep)
    prev_b = sum(kv_bytes(x) for x in cache.previous)
    curr_b = sum(kv_bytes(x) for x in cache.current)
    deep_tok = cache.deep[0].shape[2] if cache.deep is not None else 0
    prev_tok_sum = sum(x[0].shape[2] for x in cache.previous if x is not None)
    curr_tok_sum = sum(x[0].shape[2] for x in cache.current if x is not None)
    return {
        "deep_bytes": deep_b,
        "previous_bytes": prev_b,
        "current_bytes": curr_b,
        "total_bytes": deep_b + prev_b + curr_b,
        "deep_tok": deep_tok,
        "prev_tok_layer_sum": prev_tok_sum,
        "curr_tok_layer_sum": curr_tok_sum,
        "total_slot_layer_sum": deep_tok + prev_tok_sum + curr_tok_sum,
    }


@torch.no_grad()
def run_boundary_parity_suite() -> dict:
    """Issue #2 Q2: chunk-boundary parity across C-1, C, C+1, 2C-1, 2C, 2C+1, 3C+7."""
    C = 32
    L = 6
    results = {}
    for dtype_name, dtype in [("fp32", torch.float32), ("fp16", torch.float16)]:
        for impl in ("eager", "sdpa"):
            torch.manual_seed(20261226)
            cfg = CustomRecurrentMarinAKV254ReuseKVConfig(
                vocab_size=256,
                hidden_size=128,
                intermediate_size=256,
                num_hidden_layers=L,
                num_attention_heads=4,
                num_key_value_heads=2,
                chunk_size=C,
                v_gap=L,
                max_position_embeddings=512,
                attn_implementation=impl,
            )
            model = CustomRecurrentMarinAKV254ReuseKVForCausalLM(cfg).to(DEVICE, dtype=dtype).eval()
            # Give non-trivial learned prev_chunk_alphas and deep_v_scale
            for layer in model.model.layers:
                layer.self_attn.prev_chunk_alphas.copy_(torch.tensor([-0.7, 0.9], device=DEVICE, dtype=dtype))
                layer.self_attn.deep_v_scale.copy_(torch.tensor([0.85, 1.15], device=DEVICE, dtype=dtype))

            lengths = [C - 1, C, C + 1, 2 * C - 1, 2 * C, 2 * C + 1, 3 * C + 7]
            cases = []
            for seq_len in lengths:
                ids = torch.randint(0, 256, (1, seq_len), device=DEVICE)
                # 1. Full single-shot forward
                out_full = model(input_ids=ids, use_cache=True)
                logits_full = out_full.logits.float()

                # 2. Split prefill + token-by-token decode across boundaries
                split_pt = max(1, seq_len - 5)
                out_pre = model(input_ids=ids[:, :split_pt], use_cache=True)
                cache = out_pre.past_key_values
                seg_logits = [out_pre.logits.float()]
                for pos in range(split_pt, seq_len):
                    step_out = model(input_ids=ids[:, pos:pos + 1], past_key_values=cache, use_cache=True)
                    cache = step_out.past_key_values
                    seg_logits.append(step_out.logits.float())
                logits_inc = torch.cat(seg_logits, dim=1)

                # 3. 3-segment ragged chunk split (e.g., 19 + 29 + rest)
                cache3 = None
                seg3 = []
                p0 = min(19, seq_len)
                p1 = min(48, seq_len)
                cuts = sorted(set([0, p0, p1, seq_len]))
                for a, b in zip(cuts[:-1], cuts[1:]):
                    o = model(input_ids=ids[:, a:b], past_key_values=cache3, use_cache=True)
                    cache3 = o.past_key_values
                    seg3.append(o.logits.float())
                logits_3seg = torch.cat(seg3, dim=1)

                # 4. Batched (B=4) vs solo prompt parity
                batch_ids = torch.cat([ids, torch.randint(0, 256, (3, seq_len), device=DEVICE)], dim=0)
                logits_batch = model(input_ids=batch_ids, use_cache=False).logits[0:1].float()

                # Audit actual LastKVCache live slot count vs paper formula
                cstats = cache_tensor_bytes(out_full.past_key_values)
                paper_slots = seq_len + (L - 1) * C if seq_len >= C else L * seq_len
                c_done, r_rem = divmod(seq_len, C)
                impl_expected = L * r_rem if c_done == 0 else c_done * C + L * C + L * r_rem
                assert cstats["total_slot_layer_sum"] == impl_expected, (cstats, impl_expected)

                lp_full = F.log_softmax(logits_full[:, -1, :], dim=-1)
                lp_inc = F.log_softmax(logits_inc[:, -1, :], dim=-1)
                lp_3seg = F.log_softmax(logits_3seg[:, -1, :], dim=-1)
                lp_batch = F.log_softmax(logits_batch[:, -1, :], dim=-1)

                cases.append({
                    "seq_len": seq_len,
                    "chunk_rel": f"{c_done}C+{r_rem}",
                    "max_abs_logit_inc": float((logits_full - logits_inc).abs().max().item()),
                    "max_abs_logprob_inc": float((lp_full - lp_inc).abs().max().item()),
                    "max_abs_logit_3seg": float((logits_full - logits_3seg).abs().max().item()),
                    "max_abs_logprob_3seg": float((lp_full - lp_3seg).abs().max().item()),
                    "max_abs_logit_batch_vs_solo": float((logits_full - logits_batch).abs().max().item()),
                    "max_abs_logprob_batch_vs_solo": float((lp_full - lp_batch).abs().max().item()),
                    "paper_slots": paper_slots,
                    "impl_live_slots": cstats["total_slot_layer_sum"],
                    "impl_minus_paper_slots": cstats["total_slot_layer_sum"] - paper_slots,
                    "standard_full_kv_slots": L * seq_len,
                })
            results[f"{dtype_name}_{impl}"] = {
                "max_logit_inc_across_all": max(x["max_abs_logit_inc"] for x in cases),
                "max_logprob_inc_across_all": max(x["max_abs_logprob_inc"] for x in cases),
                "max_logit_3seg_across_all": max(x["max_abs_logit_3seg"] for x in cases),
                "max_logit_batch_vs_solo": max(x["max_abs_logit_batch_vs_solo"] for x in cases),
                "cases": cases,
            }
    return results


@torch.no_grad()
def run_32layer_vram_throughput_curve() -> dict:
    """
    Issue #2 Q1: Real 32-layer GQA (8 KV heads, head_dim=128, FP16 — exact Llama-3-8B / 3B KV geometry!)
    persistent KV vs peak total CUDA VRAM vs prefill TTFT vs decode tok/s on GTX 1650 (4 GiB).
    Uses slim MLP/hidden width so model weights fit easily (~38 MiB) and KV cache dominates VRAM cleanly!
    """
    L = 32
    C = 1024
    num_q_heads = 8
    num_kv_heads = 8  # 8 KV heads * 128 head_dim * 2 (K,V) * 2 B (fp16) * 32 layers = 128 KiB/token = exact Llama-3-8B KV size!
    head_dim = 128
    hidden = 1024  # matches 8*128, slim MLP=512 so weights stay small (~160 MiB) while KV geometry is 100% authentic Llama-3-8B!
    inter = 512

    lkv_cfg = CustomRecurrentMarinAKV254ReuseKVConfig(
        vocab_size=2048,
        hidden_size=hidden,
        intermediate_size=inter,
        num_hidden_layers=L,
        num_attention_heads=num_q_heads,
        num_key_value_heads=num_kv_heads,
        head_dim=head_dim,
        chunk_size=C,
        v_gap=L,
        max_position_embeddings=65536,
        attn_implementation="sdpa",
    )
    std_cfg = LlamaConfig(
        vocab_size=2048,
        hidden_size=hidden,
        intermediate_size=inter,
        num_hidden_layers=L,
        num_attention_heads=num_q_heads,
        num_key_value_heads=num_kv_heads,
        head_dim=head_dim,
        max_position_embeddings=65536,
        _attn_implementation="sdpa",
    )

    seq_lens = [512, 1024, 2048, 4096, 8192, 16384, 24576, 32768]
    decode_steps = 16

    def bench_model(kind: str):
        rows = []
        gc.collect()
        torch.cuda.empty_cache()
        if kind == "lastkv":
            model = CustomRecurrentMarinAKV254ReuseKVForCausalLM(lkv_cfg).to(DEVICE, dtype=torch.float16).eval()
        else:
            model = LlamaForCausalLM(std_cfg).to(DEVICE, dtype=torch.float16).eval()
        weight_mib = sum(p.numel() * p.element_size() for p in model.parameters()) / (1024 ** 2)

        for T in seq_lens:
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(DEVICE)
            try:
                ids = torch.randint(0, 2048, (1, T), device=DEVICE)
                # Warmup sync + prefill TTFT (chunked in 1024 blocks for standard too if T>=8192? No, standard prefill direct!)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                out = model(input_ids=ids, use_cache=True, logits_to_keep=1)
                torch.cuda.synchronize()
                ttft_ms = (time.perf_counter() - t0) * 1000.0
                cache = out.past_key_values

                # Measure persistent KV bytes immediately after prefill
                if kind == "lastkv":
                    kv_bytes = cache_tensor_bytes(cache)["total_bytes"]
                else:
                    # Transformers v5 DynamicCache stores .layers[i].keys / .values or tuple
                    if hasattr(cache, "layers"):
                        kv_bytes = sum(
                            (ly.keys.numel() * ly.keys.element_size() + ly.values.numel() * ly.values.element_size())
                            for ly in cache.layers
                        )
                    else:
                        kv_bytes = sum(
                            t.numel() * t.element_size() for layer_kv in cache for t in layer_kv
                        )

                # Decode 16 tokens one-by-one
                next_tok = out.logits[:, -1:, :].argmax(dim=-1)
                torch.cuda.synchronize()
                td0 = time.perf_counter()
                for _ in range(decode_steps):
                    o_dec = model(input_ids=next_tok, past_key_values=cache, use_cache=True, logits_to_keep=1)
                    cache = o_dec.past_key_values
                    next_tok = o_dec.logits[:, -1:, :].argmax(dim=-1)
                torch.cuda.synchronize()
                dec_s = time.perf_counter() - td0
                dec_tps = decode_steps / max(dec_s, 1e-9)
                peak_mib = torch.cuda.max_memory_allocated(DEVICE) / (1024 ** 2)
                kv_after_dec_mib = (
                    cache_tensor_bytes(cache)["total_bytes"] / (1024 ** 2)
                    if kind == "lastkv"
                    else (
                        sum(
                            (ly.keys.numel() * ly.keys.element_size() + ly.values.numel() * ly.values.element_size())
                            for ly in cache.layers
                        ) / (1024 ** 2)
                        if hasattr(cache, "layers")
                        else sum(t.numel() * t.element_size() for layer_kv in cache for t in layer_kv) / (1024 ** 2)
                    )
                )
                rows.append({
                    "T": T,
                    "status": "OK",
                    "weight_mib": round(weight_mib, 2),
                    "persistent_kv_prefill_mib": round(kv_bytes / (1024 ** 2), 2),
                    "persistent_kv_after_decode_mib": round(kv_after_dec_mib, 2),
                    "peak_total_vram_mib": round(peak_mib, 2),
                    "prefill_ttft_ms": round(ttft_ms, 2),
                    "decode_tok_per_s": round(dec_tps, 2),
                })
                del out, cache, ids, next_tok
            except torch.cuda.OutOfMemoryError as exc:
                rows.append({"T": T, "status": "CUDA_OOM", "error": str(exc)[:180]})
                gc.collect()
                torch.cuda.empty_cache()
        del model
        gc.collect()
        torch.cuda.empty_cache()
        return rows

    return {
        "geometry": {
            "num_layers": L,
            "chunk_size": C,
            "num_q_heads": num_q_heads,
            "num_kv_heads": num_kv_heads,
            "head_dim": head_dim,
            "kv_bytes_per_token_full_fp16": L * num_kv_heads * head_dim * 2 * 2,
            "note": "Exact Llama-3-8B KV geometry (32 layers, 8 GQA KV heads, head_dim=128, FP16 = 128 KiB/tok full KV) with slim MLP=512 so weights (~200 MiB) leave ~3.5 GiB VRAM for KV scaling on GTX 1650.",
        },
        "lastkv": bench_model("lastkv"),
        "standard_full_kv": bench_model("standard"),
    }


def main():
    print(f"Running on {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'})", flush=True)
    t0 = time.perf_counter()
    parity = run_boundary_parity_suite()
    print("=== PARITY SUMMARY ===", flush=True)
    for k, v in parity.items():
        print(f"  {k}: max_logit_inc={v['max_logit_inc_across_all']:.3e} max_lp_inc={v['max_logprob_inc_across_all']:.3e} max_logit_3seg={v['max_logit_3seg_across_all']:.3e} max_batch_vs_solo={v['max_logit_batch_vs_solo']:.3e}", flush=True)

    scaling = run_32layer_vram_throughput_curve()
    print("=== 32-LAYER SCALING SUMMARY ===", flush=True)
    for a, b in zip(scaling["lastkv"], scaling["standard_full_kv"]):
        T = a["T"]
        s_a = f"KV={a['persistent_kv_prefill_mib']}MiB peak={a['peak_total_vram_mib']}MiB TTFT={a['prefill_ttft_ms']}ms dec={a['decode_tok_per_s']}t/s" if a["status"] == "OK" else a["status"]
        s_b = f"KV={b['persistent_kv_prefill_mib']}MiB peak={b['peak_total_vram_mib']}MiB TTFT={b['prefill_ttft_ms']}ms dec={b['decode_tok_per_s']}t/s" if b["status"] == "OK" else b["status"]
        print(f"  T={T:5d} | LastKV: {s_a} || FullKV: {s_b}", flush=True)

    report = {
        "schema": "scagi-lastkv-gpu-parity-vram-v1.0",
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "torch_version": torch.__version__,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "boundary_parity": parity,
        "vram_throughput_scaling": scaling,
    }
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8", newline="\n")
    print("WROTE:", OUT, flush=True)


if __name__ == "__main__":
    main()
