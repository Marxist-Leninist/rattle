#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Full Verification, Interleaved Paired Speed Benchmark & 180-Item Held-Out Accuracy Suite
for the Zero-Axiom Pure-Rattle + AVX2/FMA/F16C/Q8_0 AGILLM-3 700M v21 CPU Engine.

Strict rules:
- CPU-only (`CUDA_VISIBLE_DEVICES=""`), `nice -n 10`, `OMP_WAIT_POLICY=PASSIVE`.
- Reads `/dev/shm/v21-080530/agillm3-v21-reasoning-merged.pt` and `chat_rows_v2.pt` read-only.
- Zero edits to live services, zero GPU touches.
"""
import argparse
import ctypes as C
import json
import os
import statistics
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch
from torch.nn import functional as F

RELEASE_DIR = Path(__file__).resolve().parent
ENGINE_DIR = Path(__file__).resolve().parent
CKPT_PATH = "/dev/shm/v21-080530/agillm3-v21-reasoning-merged.pt"

sys.path.insert(0, str(ENGINE_DIR))

import chat_inference
import reasoner
from rattle_700m_model import EXAMPLE, Rattle700mLibrary, Rattle700mModel

REASON_PROMPTS = [
    ("algebra_example", EXAMPLE),
    ("logic_order", "Veda is older than Wren. Joel is older than Gale. Gale is older than Veda. Who is the oldest?"),
    ("string_reverse", "Reverse the letters of anchor."),
]

CHAT_PROMPTS = [
    "hi",
    "how are you",
    "who are you",
    "what is an LLM?",
]


def load_baseline(merged_path: str | None, base_path: str | None, adapter_path: str | None):
    if merged_path and Path(merged_path).exists():
        return reasoner.Model.from_merged(merged_path)
    return reasoner.Model(base=base_path, adapter=adapter_path)


def load_rattle(merged_path: str | None, base_path: str | None, adapter_path: str | None, mode: str, ar_mode: str, threads: int):
    if merged_path and Path(merged_path).exists():
        return Rattle700mModel.from_merged(merged_path, mode=mode, ar_mode=ar_mode, threads=threads)
    return Rattle700mModel.from_base_and_adapter(base_path, adapter_path, mode=mode, ar_mode=ar_mode, threads=threads, verify_sha=False)


def run_unit_checks(lib: Rattle700mLibrary) -> dict:
    # 1. Negative runtime gate rejections
    gate_checks = {
        "valid_gemv_shape": lib.proved.rattle_700m_verify_gemv_shape(128815, 1024, 8, 2) == 1,
        "reject_bad_mode": lib.proved.rattle_700m_verify_gemv_shape(128815, 1024, 8, 3) == 0,
        "reject_unaligned_cols": lib.proved.rattle_700m_verify_gemv_shape(128815, 1000, 8, 2) == 0,
        "valid_q8_bounds": lib.proved.rattle_700m_verify_q8_bounds(4096, 127, 127) == 1,
        "reject_q8_sat_128": lib.proved.rattle_700m_verify_q8_bounds(4096, 128, 127) == 0,
        "valid_kv_write": lib.proved.rattle_700m_verify_kv_write(27, 287, 1, 288, 28) == 1,
        "reject_kv_oob": lib.proved.rattle_700m_verify_kv_write(27, 288, 1, 288, 28) == 0,
        "reject_overlap_ptr": lib.proved.rattle_700m_verify_disjoint(4096, 1024, 8192, 1024, 4500, 1024) == 0,
        "reject_unproved_selfopt": not lib.selfopt_admit_winner(0, 0, 100, 500),
        "reject_slower_selfopt": not lib.selfopt_admit_winner(0, 1, 600, 500),
        "admit_faster_proved_selfopt": lib.selfopt_admit_winner(2, 1, 250, 500),
    }
    assert all(gate_checks.values()), f"Gate check failed: {gate_checks}"

    # 2. Poison-fill GEMV parity
    torch.manual_seed(42)
    gemv_checks = []
    for rows, cols in [(3072, 1024), (4096, 1024), (1024, 4096)]:
        W = torch.randn(rows, cols, dtype=torch.float32) * 0.05
        b = torch.randn(rows, dtype=torch.float32) * 0.02
        x = torch.randn(cols, dtype=torch.float32)
        ref = F.linear(x, W, b)
        for m_id, m_name in [(0, "fp32"), (1, "f16c"), (2, "q8")]:
            y = torch.full((rows,), float("nan"), dtype=torch.float32)
            rc = lib.c.rattle_700m_unit_gemv(
                C.c_void_p(W.data_ptr()), C.c_void_p(b.data_ptr()),
                C.c_void_p(x.data_ptr()), C.c_void_p(y.data_ptr()),
                rows, cols, m_id, 8,
            )
            assert rc == 0 and torch.isfinite(y).all()
            max_abs = float((y - ref).abs().max().item())
            cos = float(F.cosine_similarity(y.unsqueeze(0), ref.unsqueeze(0)).item())
            gemv_checks.append({
                "shape": f"{rows}x{cols}", "mode": m_name,
                "max_abs": round(max_abs, 6), "cosine": round(cos, 6),
            })
            if m_id == 0:
                assert max_abs < 1e-5
            elif m_id == 1:
                assert cos > 0.99999
            else:
                assert cos > 0.9995

    # 3. Extremal K=4096 Q8 saturation-freedom test
    W_ext = torch.ones(64, 4096, dtype=torch.float32)
    W_ext[1::2] = -1.0
    x_ext = torch.ones(4096, dtype=torch.float32)
    y_ext = torch.full((64,), float("nan"), dtype=torch.float32)
    rc = lib.c.rattle_700m_unit_gemv(
        C.c_void_p(W_ext.data_ptr()), C.c_void_p(0),
        C.c_void_p(x_ext.data_ptr()), C.c_void_p(y_ext.data_ptr()),
        64, 4096, 2, 8,
    )
    assert rc == 0
    pos_err = float((y_ext[0::2] - 4096.0).abs().max().item())
    neg_err = float((y_ext[1::2] + 4096.0).abs().max().item())
    assert pos_err < 1e-2 and neg_err < 1e-2
    return {
        "gate_checks": gate_checks,
        "gemv_poison_fill_checks": gemv_checks,
        "q8_extremal_k4096": {"pos_max_err": pos_err, "neg_max_err": neg_err, "passed": True},
    }


def run_paired_benchmarks(
    lib: Rattle700mLibrary,
    merged_path: str | None,
    base_path: str | None,
    adapter_path: str | None,
    threads_list=(2, 8),
    rounds=3,
) -> dict:
    import gc
    base_m = load_baseline(merged_path, base_path, adapter_path)
    chat_rows_path = RELEASE_DIR / "chat_rows_v2.pt"
    chat_rows = chat_inference.TextRows(str(chat_rows_path)) if chat_rows_path.exists() else None

    results_by_threads = {}

    for n_threads in threads_list:
        print(f"\n=== PAIRED BENCHMARK threads={n_threads} (rounds={rounds}, low-RAM 1-model-at-a-time) ===", flush=True)
        pack_times = {}
        example_runs = {f"example_k{p}": {"candidates": {}, "baseline_samples": []} for p in (1, 4)}
        prompt_suite_map = {}

        # Baseline single pass over prompt suite
        torch.set_num_threads(n_threads)
        _ = base_m.answer(EXAMPLE, passes=1, limit=4)
        for tag, q in REASON_PROMPTS:
            rb = base_m.answer(q, passes=1, limit=96)
            prompt_suite_map[("reason", tag)] = {
                "kind": "reason", "tag": tag, "question": q,
                "baseline_s": rb["elapsed_s"], "baseline_tok": rb["tokens"],
                "baseline_text": rb["text"],
            }
        if chat_rows is not None:
            for q in CHAT_PROMPTS:
                rb = chat_inference.answer_chat(base_m, chat_rows, q, passes=1, limit=64)
                prompt_suite_map[("chat_v2", q)] = {
                    "kind": "chat_v2", "tag": q, "question": q,
                    "baseline_s": rb["elapsed_s"], "baseline_tok": rb["tokens"],
                    "baseline_text": rb["text"],
                }

        # Evaluate ONE Rattle mode at a time to keep RAM lean (<1.8 GB) on shared hosts,
        # using strict interleaved AB / BA paired trials directly adjacent to baseline.
        for mode in ("fp32", "f16c", "q8"):
            rm = load_rattle(merged_path, base_path, adapter_path, mode=mode, ar_mode=mode, threads=n_threads)
            pack_times[mode] = rm.pack_elapsed_s
            _ = rm.answer(EXAMPLE, passes=1, limit=4)

            for passes in (1, 4):
                key = f"example_k{passes}"
                base_list = []
                cand_list = []
                for rnd in range(rounds):
                    if rnd % 2 == 0:
                        torch.set_num_threads(n_threads)
                        rb = base_m.answer(EXAMPLE, passes=passes, limit=96)
                        rr = rm.answer(EXAMPLE, passes=passes, limit=96)
                    else:
                        rr = rm.answer(EXAMPLE, passes=passes, limit=96)
                        torch.set_num_threads(n_threads)
                        rb = base_m.answer(EXAMPLE, passes=passes, limit=96)
                    rb["tok_s"] = round(rb["tokens"] / rb["elapsed_s"], 2) if rb["elapsed_s"] > 0 else 0.0
                    base_list.append(rb)
                    cand_list.append(rr)

                base_text = base_list[0]["text"]
                base_med_s = statistics.median([x["elapsed_s"] for x in base_list])
                cand_med_s = round(statistics.median([x["elapsed_s"] for x in cand_list]), 4)
                cand_med_tok_s = round(statistics.median([x["tok_s"] for x in cand_list]), 2)
                exact = all(x["text"] == base_text for x in cand_list)
                rec = {
                    "median_elapsed_s": cand_med_s,
                    "median_tok_s": cand_med_tok_s,
                    "paired_baseline_median_s": round(base_med_s, 4),
                    "paired_baseline_median_tok_s": round(statistics.median([x["tok_s"] for x in base_list]), 2),
                    "speedup_vs_matched_base": round(base_med_s / cand_med_s, 2) if cand_med_s > 0 else 0.0,
                    "tokens": cand_list[0]["tokens"],
                    "exact_text_match": exact,
                    "finish_reason": cand_list[0]["finish_reason"],
                    "median_prefill_s": round(statistics.median([x["prefill_s"] for x in cand_list]), 4),
                    "median_backbone_s": round(statistics.median([x["backbone_s"] for x in cand_list]), 4),
                    "median_refine_s": round(statistics.median([x["refine_s"] for x in cand_list]), 4),
                    "median_ar_s": round(statistics.median([x["ar_s"] for x in cand_list]), 4),
                    "relu_sparsity": cand_list[0]["relu_sparsity"],
                }
                example_runs[key]["candidates"][mode] = rec
                example_runs[key]["baseline_samples"].extend(base_list)
                example_runs[key]["baseline_text"] = base_text
                print(
                    f"  [t={n_threads} k={passes}] {mode:5s}: {cand_med_s:6.4f}s ({cand_med_tok_s:5.2f} tok/s) "
                    f"vs paired_base {base_med_s:6.4f}s ({rec['paired_baseline_median_tok_s']:5.2f} tok/s) -> "
                    f"{rec['speedup_vs_matched_base']:.2f}x exact={exact} sp={rec['relu_sparsity']:.3f}",
                    flush=True,
                )

            # Prompt suite (reasoning + chat_rows_v2)
            for tag, q in REASON_PROMPTS:
                row = prompt_suite_map[("reason", tag)]
                rr = rm.answer(q, passes=1, limit=96)
                row[mode] = {
                    "elapsed_s": rr["elapsed_s"], "tok_s": rr["tok_s"],
                    "speedup": round(row["baseline_s"] / rr["elapsed_s"], 2),
                    "exact": rr["text"] == row["baseline_text"],
                    "relu_sparsity": rr["relu_sparsity"],
                    "text": rr["text"],
                }
            if chat_rows is not None:
                for q in CHAT_PROMPTS:
                    row = prompt_suite_map[("chat_v2", q)]
                    rr = rm.answer_chat(q, rows=chat_rows, passes=1, limit=64)
                    row[mode] = {
                        "elapsed_s": rr["elapsed_s"], "tok_s": rr["tok_s"],
                        "speedup": round(row["baseline_s"] / rr["elapsed_s"], 2),
                        "exact": rr["text"] == row["baseline_text"],
                        "relu_sparsity": rr["relu_sparsity"],
                        "text": rr["text"],
                    }

            rm.close()
            del rm
            gc.collect()

        # Finalize aggregate baseline & proved Rattle self-opt winner selection
        for passes in (1, 4):
            key = f"example_k{passes}"
            bs = example_runs[key].pop("baseline_samples")
            b_med_s = round(statistics.median([x["elapsed_s"] for x in bs]), 4)
            b_med_tok = round(statistics.median([x["tok_s"] for x in bs]), 2)
            example_runs[key]["candidates"]["baseline"] = {
                "median_elapsed_s": b_med_s,
                "median_tok_s": b_med_tok,
                "speedup_vs_matched_base": 1.0,
                "tokens": bs[0]["tokens"],
                "exact_text_match": True,
                "finish_reason": bs[0]["finish_reason"],
            }
            cands_only = ["fp32", "f16c", "q8"]
            gate_ok = [1 if example_runs[key]["candidates"][c]["exact_text_match"] else 0 for c in cands_only]
            med_ns = [int(round(example_runs[key]["candidates"][c]["median_elapsed_s"] * 1e9)) for c in cands_only]
            base_ns = int(round(b_med_s * 1e9))
            win_idx = lib.selfopt_select(gate_ok, med_ns)
            admitted = (
                lib.selfopt_admit_winner(win_idx, gate_ok[win_idx], med_ns[win_idx], base_ns)
                if 0 <= win_idx < len(cands_only) else False
            )
            example_runs[key]["rattle_selfopt"] = {
                "candidates": cands_only,
                "gate_ok": gate_ok,
                "median_ns": med_ns,
                "baseline_ns": base_ns,
                "winner_idx": win_idx,
                "winner_name": cands_only[win_idx] if 0 <= win_idx < len(cands_only) else None,
                "admitted": admitted,
            }

        prompt_suite = list(prompt_suite_map.values())
        exact_counts = {
            c: f"{sum(1 for r in prompt_suite if r[c]['exact'])}/{len(prompt_suite)}"
            for c in ("fp32", "f16c", "q8")
        }
        print(f"  [t={n_threads} suite exact match] {exact_counts}", flush=True)

        results_by_threads[f"t{n_threads}"] = {
            "threads": n_threads,
            "pack_elapsed_s": pack_times,
            "example_runs": example_runs,
            "prompt_suite": prompt_suite,
            "suite_exact_counts": exact_counts,
        }

    return results_by_threads


def _detect_cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return "unknown CPU"


def run_heldout_180_eval(
    merged_path: str | None,
    base_path: str | None,
    adapter_path: str | None,
    audit_path_arg: str | None = None,
    modes=("q8", "f16c"),
    threads=8,
    passes=1,
    checkpoint_cb=None,
) -> dict:
    # Load exact 180-item test set from reason700m_v2.py (seed 99123, 6 families x 30 items)
    import importlib.util
    import types
    if "blend" not in sys.modules:
        sys.modules["blend"] = types.SimpleNamespace(Blend=object)
    try:
        import pyarrow.parquet  # noqa: F401
    except ImportError:
        pa_mod = types.ModuleType("pyarrow")
        pq_mod = types.ModuleType("pyarrow.parquet")
        pa_mod.parquet = pq_mod
        sys.modules["pyarrow"] = pa_mod
        sys.modules["pyarrow.parquet"] = pq_mod
    spec = importlib.util.spec_from_file_location("r700v2", str(RELEASE_DIR / "reason700m_v2.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    audit_candidates = [Path(audit_path_arg)] if audit_path_arg else []
    audit_candidates += [
        Path("/workspace/dot_eval_regression_20261117/audit.json"),
        Path("/workspace/agy-gpt1-full-20261227/audit.json"),
        Path("/workspace/agy-reason700m-rl-20261227/audit.json"),
    ]
    audit_path = next((p for p in audit_candidates if p and p.exists()), None)
    audit_items = json.loads(audit_path.read_text()) if audit_path else []
    _, _, _, test_reason, _ = mod.build_datasets(audit_items, str(RELEASE_DIR))
    assert len(test_reason) == 180, f"Expected 180 test items, got {len(test_reason)}"
    print(f"\n=== HELD-OUT 180-ITEM REASONING EVAL (passes={passes}, threads={threads}, audit={audit_path}) ===", flush=True)

    eval_out = {"n_items": len(test_reason), "passes": passes, "threads": threads, "audit_path": str(audit_path), "modes": {}}
    saved_outputs = {}

    for mode in modes:
        rm = load_rattle(merged_path, base_path, adapter_path, mode=mode, ar_mode=mode, threads=threads)
        t0 = time.perf_counter()
        exact_hits = 0
        wellformed = 0
        per_fam = {}
        total_toks = 0
        relu_tot = 0
        relu_act = 0
        outs = []

        for idx, item in enumerate(test_reason):
            r = rm.answer(item["question"], passes=passes, limit=96)
            txt = r["text"]
            pred = mod.extract_answer(txt)
            ok = mod.norm_ans(pred) == mod.norm_ans(item["answer"])
            wf = ("<think>" in txt) and ("</think>" in txt) and ("Answer:" in txt)
            exact_hits += int(ok)
            wellformed += int(wf)
            fam = item["family"]
            per_fam.setdefault(fam, [0, 0])
            per_fam[fam][0] += int(ok)
            per_fam[fam][1] += 1
            total_toks += r["tokens"]
            st = rm.get_stats()
            relu_tot += st["ff2_total_neurons"]
            relu_act += st["ff2_active_neurons"]
            outs.append(txt)
            if (idx + 1) % 30 == 0:
                dt = time.perf_counter() - t0
                print(
                    f"  [{mode} {idx+1:3d}/180] exact={exact_hits}/{idx+1} ({100.0*exact_hits/(idx+1):.1f}%) "
                    f"avg_tok_s={total_toks/dt:.2f} elapsed={dt:.1f}s",
                    flush=True,
                )

        dt = time.perf_counter() - t0
        saved_outputs[mode] = outs
        eval_out["modes"][mode] = {
            "exact": exact_hits,
            "n": 180,
            "acc_pct": round(100.0 * exact_hits / 180.0, 2),
            "wellformed": wellformed,
            "wellformed_pct": round(100.0 * wellformed / 180.0, 2),
            "per_family": {f: {"exact": v[0], "n": v[1]} for f, v in per_fam.items()},
            "total_tokens": total_toks,
            "total_elapsed_s": round(dt, 2),
            "avg_tok_s": round(total_toks / dt, 2) if dt > 0 else 0.0,
            "avg_relu_sparsity": round(1.0 - (relu_act / relu_tot), 4) if relu_tot > 0 else 0.0,
        }
        rm.close()
        if checkpoint_cb is not None:
            checkpoint_cb(eval_out)

    if "f16c" in saved_outputs and "q8" in saved_outputs:
        same = sum(1 for a, b in zip(saved_outputs["f16c"], saved_outputs["q8"]) if a == b)
        eval_out["q8_vs_f16c_exact_text_matches"] = f"{same}/180"
        print(f"  [PARITY] q8 vs f16c exact text matches across 180 items: {same}/180", flush=True)

    return eval_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ENGINE_DIR / "bench_receipt.json")
    ap.add_argument("--merged", type=str, default=None)
    ap.add_argument("--base", type=str, default="/workspace/agillm3-v21-two-expert-checkpoints/original-v21.pt")
    ap.add_argument("--adapter", type=str, default=str(ENGINE_DIR / "adapter_reason700m_v2_mix25_simplex.pt"))
    ap.add_argument("--audit", type=str, default=None)
    ap.add_argument("--host-label", type=str, default=None)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--skip-paired", action="store_true")
    ap.add_argument("--skip-180", action="store_true")
    args = ap.parse_args()

    lib = Rattle700mLibrary(ENGINE_DIR)
    unit = run_unit_checks(lib)
    print("[UNIT] All negative gates, poison-fill GEMVs, and K=4096 Q8 saturation checks PASSED", flush=True)

    receipt = {
        "schema": "rattle-700m-cpu-infer-bench-receipt-v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "host": args.host_label or f"{_detect_cpu_model()} (CPU-only)",
        "cpu_model": _detect_cpu_model(),
        "omp_wait_policy": os.environ.get("OMP_WAIT_POLICY", "unset"),
        "checkpoint": args.merged if (args.merged and Path(args.merged).exists()) else f"{args.base} + {args.adapter}",
        "unit_verification": unit,
        "paired_benchmarks": None,
        "heldout_180_eval": None,
    }

    def _save():
        receipt["timestamp_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        args.out.write_text(json.dumps(receipt, indent=2) + "\n")

    if not args.skip_paired:
        receipt["paired_benchmarks"] = run_paired_benchmarks(
            lib, args.merged, args.base, args.adapter, threads_list=(2, 8), rounds=args.rounds
        )
        _save()
        print(f"[CHECKPOINT] Saved paired benchmarks -> {args.out}", flush=True)

    if not args.skip_180:
        def _cb(ev):
            receipt["heldout_180_eval"] = ev
            _save()
        receipt["heldout_180_eval"] = run_heldout_180_eval(
            args.merged, args.base, args.adapter, audit_path_arg=args.audit,
            modes=("q8", "f16c"), threads=8, passes=1, checkpoint_cb=_cb,
        )
        _save()

    print(f"\n[SAVED] {args.out}", flush=True)


if __name__ == "__main__":
    main()
