#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""v2 Verification & Apples-to-Apples Benchmark Suite for Pure-Rattle + AVX2/F16C/Q8_0
+ Verified-Prefix Speculative Decoding on AGILLM-3 700M v21 (+ Mix25 Simplex + Chat Rows v2).

Strictly CPU-only (CUDA_VISIBLE_DEVICES=""), loads ONE model at a time (<2.5 GB RAM),
and benchmarks the EXACT 6 website reasoning prompts (345 tokens, speed/bench_ids.py)
and 8 chat prompts (chat_rows_v2.pt + speed/proposals.json) at t=2 and t=8.
"""
import ctypes as C
import gc
import hashlib
import itertools
import json
import os
import platform
import resource
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

WORK_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(WORK_DIR))
sys.path.insert(0, str(WORK_DIR / "speed"))

import numpy as np
import torch

from chat_inference import TextRows, answer_chat as pt_answer_chat
from rattle_700m_model import Rattle700mLibrary, Rattle700mModel
from reasoner import Model as SerialModel
from speed.fast import Model as PyTorchSpecModel

BASE_PATH = "/workspace/agillm3-v21-two-expert-checkpoints/original-v21.pt"
ADAPTER_PATH = str(WORK_DIR / "adapter_reason700m_v2_mix25_simplex.pt")
CHAT_ROWS_PATH = str(WORK_DIR / "chat_rows_v2.pt")
PROPOSALS_PATH = str(WORK_DIR / "speed" / "proposals.json")
OUT_PATH = WORK_DIR / "spec_bench_receipt.json"

# Exact 6 website reasoning prompts (345 total tokens) from speed/bench_ids.py
CASES_6 = [
    ("Multiply a secret number by 2 and subtract 12 to get 6. What is the secret number?", 2),
    ("What is 37 plus 15?", 4),
    ("Find x if 3x + 13 = 28.", 1),
    ("Reverse the letters of amber.", 2),
    ("Lena bought 25 pens and gave 7 away. How many are left?", 1),
    ("What is the capital of Italy?", 4),
]

# 8 chat prompts covering greetings, identity, appreciation, and open-ended prompts
CHAT_CASES_8 = [
    ("hi", 1),
    ("how are you", 4),
    ("who are you", 2),
    ("hey!", 1),
    ("thank you!", 2),
    ("why is the sky blue?", 4),
    ("what is an LLM?", 1),
    ("Can you write a story?", 2),
]

WARMUP_Q = ("What is three plus two?", 2, 5)


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def sha256_file(path: str | Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def id_digest(ids: list[int] | tuple[int, ...]) -> str:
    return hashlib.sha256(json.dumps(list(ids)).encode()).hexdigest()


def run_exhaustive_gate_checks(lib: Rattle700mLibrary) -> dict:
    p = lib.proved
    n_checks = 0

    # 1. All 3^6 = 729 combinations for rattle_700m_spec_accept
    for a, b, c, x, y, z in itertools.product([0, 1, 128798], repeat=6):
        exp = 1 if a != x else (2 if b != y else (3 if c != z else 4))
        got = int(p.rattle_700m_spec_accept(a, b, c, x, y, z))
        assert got == exp, f"spec_accept({a},{b},{c},{x},{y},{z})={got} != {exp}"
        n_checks += 1

    # 2. Spec width checks including negative / edge values
    for avail in range(-2, 7):
        for left in range(-1, 130):
            if avail <= 0 or left <= 1:
                exp = 0
            else:
                exp = min(avail, 3, left - 1)
            got = int(p.rattle_700m_spec_width(avail, left))
            assert got == exp, f"spec_width({avail},{left})={got} != {exp}"
            n_checks += 1

    # 3. Spec keep positive + negative OOB rejections
    for prior in range(0, 289):
        for take in range(1, 5):
            got = int(p.rattle_700m_spec_keep(prior, take, 3, 512))
            assert got == prior + take, f"spec_keep({prior},{take},3,512)={got}"
            n_checks += 1
    neg_keep_cases = [
        (510, 1, 3, 512),  # prior > max_seq - (width + 1)
        (10, 0, 3, 512),   # take < 1
        (10, 5, 3, 512),   # take > width + 1
        (10, 3, 1, 512),   # take > width + 1
        (-1, 1, 3, 512),   # prior < 0
        (10, 1, 4, 512),   # width > 3
        (10, 1, 3, 513),   # max_seq > 512
    ]
    for args in neg_keep_cases:
        got = int(p.rattle_700m_spec_keep(*args))
        assert got < 0, f"Expected negative rejection for spec_keep{args}, got {got}"
        n_checks += 1

    # 4. KV rollback positive + negative rejections
    for cur in (0, 1, 32, 288, 512):
        for keep in (0, cur // 2, cur):
            assert int(p.rattle_700m_verify_kv_rollback(cur, keep, 512)) == 1
            n_checks += 1
    for cur, keep, ms in [(32, 33, 512), (32, -1, 512), (513, 32, 512), (32, 16, 513), (32, 16, 0)]:
        assert int(p.rattle_700m_verify_kv_rollback(cur, keep, ms)) == 0
        n_checks += 1

    print(f"[PART A] Exhaustive proved speculative gate checks: {n_checks} PASS", flush=True)
    return {"passed": True, "total_checks": n_checks}


def run_batch_ar_and_rollback_unit_checks(mode: str, threads: int = 8) -> dict:
    m = Rattle700mModel.from_base_and_adapter(
        BASE_PATH, ADAPTER_PATH, mode=mode, threads=threads, max_seq=512, lib_dir=WORK_DIR, verify_sha=False
    )
    try:
        # Poison-fill + numerical parity of rattle_700m_ar_head_batch vs serial rattle_700m_ar_head
        torch.manual_seed(42)
        H_test = torch.randn((4, 1024), dtype=torch.float32) * 0.5
        serial_logits = []
        serial_argmax = []
        for b in range(4):
            tok, log = m._ar_step(H_test[b], rows=None)
            serial_logits.append(log.clone())
            serial_argmax.append(tok)
        serial_logits_t = torch.stack(serial_logits, dim=0)

        ar_batch_results = {}
        for B in (1, 2, 3, 4):
            # Poison-fill buffers with NaN / -999 before calling C
            logits_b = torch.full((B, m.vocab), float("nan"), dtype=torch.float32)
            argmax_b = (C.c_int64 * 8)(*([-999] * 8))
            h_c = H_test[:B].contiguous()
            rc = m._lib.c.rattle_700m_ar_head_batch(
                m._engine, B, C.c_void_p(h_c.data_ptr()),
                C.c_void_p(logits_b.data_ptr()), argmax_b,
            )
            assert rc == 0, f"ar_head_batch(mode={mode}, B={B}, logits) failed rc={rc}"
            assert not torch.isnan(logits_b).any(), "NaN remained in poison-filled logits buffer"
            max_diff = float((logits_b - serial_logits_t[:B]).abs().max().item())
            got_arg_log = [int(argmax_b[i]) for i in range(B)]

            # Now register-only fast path (out_logits_opt == NULL)
            argmax_reg = (C.c_int64 * 8)(*([-999] * 8))
            rc2 = m._lib.c.rattle_700m_ar_head_batch(
                m._engine, B, C.c_void_p(h_c.data_ptr()),
                C.c_void_p(0), argmax_reg,
            )
            assert rc2 == 0, f"ar_head_batch(mode={mode}, B={B}, reg) failed rc={rc2}"
            got_arg_reg = [int(argmax_reg[i]) for i in range(B)]
            assert got_arg_log == serial_argmax[:B], f"argmax mismatch (logits) mode={mode} B={B}: {got_arg_log} vs {serial_argmax[:B]}"
            assert got_arg_reg == serial_argmax[:B], f"argmax mismatch (reg) mode={mode} B={B}: {got_arg_reg} vs {serial_argmax[:B]}"
            tol = 1e-4 if mode in ("fp32", "f16c") else 1e-4
            assert max_diff < tol, f"max_diff={max_diff} >= {tol} for mode={mode} B={B}"
            ar_batch_results[f"B{B}"] = {
                "max_abs_diff": round(max_diff, 8),
                "argmax_exact_logits": True,
                "argmax_exact_reg_only": True,
            }

        # O(1) KV-cache rollback exact numerical parity test (backbone + refiner)
        prompt_ids = m.encode("User: What is 37 plus 15?\nReason step by step.\nAssistant:")
        # Clean run: prompt -> [100] -> [200]
        m.reset_kv()
        h0_c = m._backbone_step(prompt_ids)
        _ = m._refine_step(h0_c, passes=2, return_all=False)
        h1_c = m._backbone_step([100])
        _ = m._refine_step(h1_c, passes=2, return_all=False)
        h2_c = m._backbone_step([200])
        r2_c = m._refine_step(h2_c, passes=2, return_all=False).clone()

        # Speculative + rollback run: prompt -> [100, 300, 400, 500] -> rollback to len(prompt)+1 -> [200]
        m.reset_kv()
        h0_s = m._backbone_step(prompt_ids)
        _ = m._refine_step(h0_s, passes=2, return_all=False)
        prior = m.get_kv_len()
        h1_s = m._backbone_step([100, 300, 400, 500])
        _ = m._refine_step(h1_s, passes=2, return_all=True)
        assert m.get_kv_len() == prior + 4 and m._ref_pos == prior + 4
        m.rollback_kv(prior + 1)
        assert m.get_kv_len() == prior + 1 and m._ref_pos == prior + 1
        h2_s = m._backbone_step([200])
        r2_s = m._refine_step(h2_s, passes=2, return_all=False).clone()

        rb_diff = float((r2_c - r2_s).abs().max().item())
        assert rb_diff < 1e-5, f"KV rollback diff too high: {rb_diff}"

        # Also check negative rollback rejection raises RuntimeError
        rejected_oob = False
        try:
            m.rollback_kv(prior + 50)
        except RuntimeError:
            rejected_oob = True
        assert rejected_oob, "Expected OOB rollback to be rejected by proved gate"

        print(f"[PART B mode={mode}] ar_head_batch B=1..4 PASS | KV rollback max_diff={rb_diff:.2e} PASS", flush=True)
        return {
            "mode": mode,
            "ar_head_batch": ar_batch_results,
            "kv_rollback_max_abs_diff": round(rb_diff, 8),
            "kv_rollback_oob_rejected": rejected_oob,
        }
    finally:
        m.close()
        del m
        gc.collect()


class CaptureTok:
    def __init__(self, tok):
        self._tok = tok
        self.ids = ()

    def encode(self, *a, **kw):
        return self._tok.encode(*a, **kw)

    def decode(self, ids, *a, **kw):
        self.ids = tuple(ids)
        return self._tok.decode(ids, *a, **kw)

    def get_vocab(self):
        return self._tok.get_vocab()


class ProvedFastCtrl:
    """Adapter exposing our zero-axiom proved Rattle speculative gates with speed/fast.py's ctrl ABI."""

    def __init__(self, proved):
        self._p = proved

    def rt_width(self, avail: int, left: int) -> int:
        return int(self._p.rattle_700m_spec_width(avail, left))

    def rt_accept(self, a: int, b: int, c: int, x: int, y: int, z: int) -> int:
        return int(self._p.rattle_700m_spec_accept(a, b, c, x, y, z))

    def rt_keep(self, prior: int, take: int) -> int:
        return int(self._p.rattle_700m_spec_keep(prior, take, 3, 512))


def bench_pytorch_arms(threads: int, rows: TextRows, lib: Rattle700mLibrary) -> dict:
    import speed.fast as _sf
    if not (WORK_DIR / "speed" / "build" / "plan.so").exists():
        _sf.load_rattle = lambda: ProvedFastCtrl(lib.proved)
    torch.set_num_threads(threads)
    m = PyTorchSpecModel(BASE_PATH, ADAPTER_PATH)
    m.tok = CaptureTok(m.tok)
    try:
        # Warmup both serial and speculative paths
        SerialModel.answer(m, *WARMUP_Q)
        PyTorchSpecModel.answer(m, *WARMUP_Q)

        out = {"threads": threads, "reasoning": {}, "chat": {}}

        for arm_name, fn in [
            ("pytorch_serial", lambda q, k: SerialModel.answer(m, q, k, 96)),
            ("pytorch_rattle_spec", lambda q, k: PyTorchSpecModel.answer(m, q, k, 96)),
        ]:
            items = []
            tot_s = 0.0
            tot_tok = 0
            tot_calls = 0
            tot_drafted = 0
            tot_acc = 0
            for q, k in CASES_6:
                t0 = time.perf_counter()
                res = fn(q, k)
                dt = time.perf_counter() - t0
                dig = id_digest(m.tok.ids)
                st = getattr(m, "last_stats", {}) if arm_name == "pytorch_rattle_spec" else {}
                calls = int(st.get("calls", res["tokens"] + (1 if res["finish_reason"] == "eos" else 0)))
                drafted = int(st.get("drafted", 0))
                acc = int(st.get("accepted", 0))
                tot_s += dt
                tot_tok += res["tokens"]
                tot_calls += calls
                tot_drafted += drafted
                tot_acc += acc
                items.append({
                    "q": q, "k": k, "tokens": res["tokens"],
                    "elapsed_s": round(dt, 4),
                    "tok_s": round(res["tokens"] / dt, 2) if dt > 0 else 0.0,
                    "forward_calls": calls, "drafted": drafted, "accepted": acc,
                    "finish_reason": res["finish_reason"],
                    "id_digest": dig, "text": res["text"],
                })
            out["reasoning"][arm_name] = {
                "total_s": round(tot_s, 4),
                "total_tokens": tot_tok,
                "avg_tok_s": round(tot_tok / tot_s, 2) if tot_s > 0 else 0.0,
                "total_forward_calls": tot_calls,
                "total_drafted": tot_drafted,
                "total_accepted": tot_acc,
                "items": items,
            }
            print(
                f"[t={threads}] {arm_name:22s}: {tot_s:7.3f}s | {tot_tok} tok | "
                f"{tot_tok/tot_s:6.2f} tok/s | calls={tot_calls} acc={tot_acc}/{tot_drafted}",
                flush=True,
            )

        # Chat 8 prompts (PyTorch serial vs PyTorch + Rattle spec)
        for arm_name, fn in [
            ("pytorch_chat_serial", lambda q, k: pt_answer_chat(m, rows, q, passes=k, limit=64)),
            ("pytorch_chat_rattle_spec", lambda q, k: PyTorchSpecModel.answer(m, q, passes=k, limit=64, rows=rows)),
        ]:
            items = []
            tot_s = 0.0
            tot_tok = 0
            tot_calls = 0
            tot_drafted = 0
            tot_acc = 0
            for q, k in CHAT_CASES_8:
                t0 = time.perf_counter()
                res = fn(q, k)
                dt = time.perf_counter() - t0
                dig = id_digest(m.tok.ids)
                st = getattr(m, "last_stats", {}) if arm_name == "pytorch_chat_rattle_spec" else {}
                calls = int(st.get("calls", res["tokens"] + (1 if res["finish_reason"] == "eos" else 0)))
                drafted = int(st.get("drafted", 0))
                acc = int(st.get("accepted", 0))
                tot_s += dt
                tot_tok += res["tokens"]
                tot_calls += calls
                tot_drafted += drafted
                tot_acc += acc
                items.append({
                    "q": q, "k": k, "tokens": res["tokens"],
                    "elapsed_s": round(dt, 4),
                    "tok_s": round(res["tokens"] / dt, 2) if dt > 0 else 0.0,
                    "forward_calls": calls, "drafted": drafted, "accepted": acc,
                    "finish_reason": res["finish_reason"],
                    "id_digest": dig, "text": res["text"],
                })
            out["chat"][arm_name] = {
                "total_s": round(tot_s, 4),
                "total_tokens": tot_tok,
                "avg_tok_s": round(tot_tok / tot_s, 2) if tot_s > 0 else 0.0,
                "total_forward_calls": tot_calls,
                "total_drafted": tot_drafted,
                "total_accepted": tot_acc,
                "items": items,
            }
            print(
                f"[t={threads}] {arm_name:26s}: {tot_s:6.3f}s | {tot_tok} tok | "
                f"{tot_tok/tot_s:6.2f} tok/s | calls={tot_calls} acc={tot_acc}/{tot_drafted}",
                flush=True,
            )

        return out
    finally:
        del m
        gc.collect()


def bench_rattle_mode(mode: str, ar_mode: str | None, tag: str, threads_list: list[int], rows: TextRows, run_chat: bool) -> dict:
    m = Rattle700mModel.from_base_and_adapter(
        BASE_PATH, ADAPTER_PATH, mode=mode, ar_mode=ar_mode, threads=threads_list[0],
        max_seq=512, lib_dir=WORK_DIR, verify_sha=False,
    )
    results_by_t = {}
    try:
        for threads in threads_list:
            m.set_threads(threads)
            # Warmup both serial and speculative paths
            m.answer(*WARMUP_Q)
            m.answer_spec(*WARMUP_Q)

            t_out = {"threads": threads, "reasoning": {}, "chat": {}}

            for suffix, fn in [
                ("serial", lambda q, k: m.answer(q, passes=k, limit=96)),
                ("spec", lambda q, k: m.answer_spec(q, passes=k, limit=96)),
            ]:
                arm_name = f"rattle_{tag}_{suffix}"
                items = []
                tot_s = 0.0
                tot_tok = 0
                tot_calls = 0
                tot_drafted = 0
                tot_acc = 0
                tot_bb = 0.0
                tot_ref = 0.0
                tot_ar = 0.0
                sparsities = []
                for q, k in CASES_6:
                    t0 = time.perf_counter()
                    res = fn(q, k)
                    dt = time.perf_counter() - t0
                    tot_s += dt
                    tot_tok += res["tokens"]
                    tot_calls += res["forward_calls"]
                    tot_drafted += res["drafted"]
                    tot_acc += res["accepted"]
                    tot_bb += res["backbone_s"]
                    tot_ref += res["refine_s"]
                    tot_ar += res["ar_s"]
                    sparsities.append(res["relu_sparsity"])
                    items.append({
                        "q": q, "k": k, "tokens": res["tokens"],
                        "elapsed_s": round(dt, 4),
                        "tok_s": round(res["tokens"] / dt, 2) if dt > 0 else 0.0,
                        "forward_calls": res["forward_calls"],
                        "drafted": res["drafted"],
                        "accepted": res["accepted"],
                        "rollbacks": res.get("rollbacks", 0),
                        "backbone_s": res["backbone_s"],
                        "refine_s": res["refine_s"],
                        "ar_s": res["ar_s"],
                        "relu_sparsity": res["relu_sparsity"],
                        "finish_reason": res["finish_reason"],
                        "id_digest": res["id_digest"],
                        "text": res["text"],
                    })
                t_out["reasoning"][arm_name] = {
                    "total_s": round(tot_s, 4),
                    "total_tokens": tot_tok,
                    "avg_tok_s": round(tot_tok / tot_s, 2) if tot_s > 0 else 0.0,
                    "total_forward_calls": tot_calls,
                    "total_drafted": tot_drafted,
                    "total_accepted": tot_acc,
                    "total_backbone_s": round(tot_bb, 4),
                    "total_refine_s": round(tot_ref, 4),
                    "total_ar_s": round(tot_ar, 4),
                    "mean_relu_sparsity": round(sum(sparsities) / len(sparsities), 4),
                    "items": items,
                }
                print(
                    f"[t={threads}] {arm_name:22s}: {tot_s:7.3f}s | {tot_tok} tok | "
                    f"{tot_tok/tot_s:6.2f} tok/s | calls={tot_calls} acc={tot_acc}/{tot_drafted} "
                    f"(bb={tot_bb:.2f}s ref={tot_ref:.2f}s ar={tot_ar:.2f}s)",
                    flush=True,
                )

            if run_chat:
                for suffix, fn in [
                    ("chat_serial", lambda q, k: m.answer_chat(q, rows=rows, passes=k, limit=64)),
                    ("chat_spec", lambda q, k: m.answer_chat_spec(q, rows=rows, proposals_path=PROPOSALS_PATH, passes=k, limit=64)),
                ]:
                    arm_name = f"rattle_{tag}_{suffix}"
                    items = []
                    tot_s = 0.0
                    tot_tok = 0
                    tot_calls = 0
                    tot_drafted = 0
                    tot_acc = 0
                    for q, k in CHAT_CASES_8:
                        t0 = time.perf_counter()
                        res = fn(q, k)
                        dt = time.perf_counter() - t0
                        tot_s += dt
                        tot_tok += res["tokens"]
                        tot_calls += res["forward_calls"]
                        tot_drafted += res["drafted"]
                        tot_acc += res["accepted"]
                        items.append({
                            "q": q, "k": k, "tokens": res["tokens"],
                            "elapsed_s": round(dt, 4),
                            "tok_s": round(res["tokens"] / dt, 2) if dt > 0 else 0.0,
                            "forward_calls": res["forward_calls"],
                            "drafted": res["drafted"],
                            "accepted": res["accepted"],
                            "finish_reason": res["finish_reason"],
                            "id_digest": res["id_digest"],
                            "text": res["text"],
                        })
                    t_out["chat"][arm_name] = {
                        "total_s": round(tot_s, 4),
                        "total_tokens": tot_tok,
                        "avg_tok_s": round(tot_tok / tot_s, 2) if tot_s > 0 else 0.0,
                        "total_forward_calls": tot_calls,
                        "total_drafted": tot_drafted,
                        "total_accepted": tot_acc,
                        "items": items,
                    }
                    print(
                        f"[t={threads}] {arm_name:26s}: {tot_s:6.3f}s | {tot_tok} tok | "
                        f"{tot_tok/tot_s:6.2f} tok/s | calls={tot_calls} acc={tot_acc}/{tot_drafted}",
                        flush=True,
                    )
            results_by_t[str(threads)] = t_out
        return {"pack_elapsed_s": m.pack_elapsed_s, "by_threads": results_by_t}
    finally:
        m.close()
        del m
        gc.collect()


def save_receipt(receipt: dict):
    OUT_PATH.write_text(json.dumps(receipt, indent=2), encoding="utf-8")


def main():
    t_all = time.perf_counter()
    print("=== AGILLM-3 700M v2 Verified-Prefix Speculative + AVX2/F16C/Q8 Benchmark ===", flush=True)
    lib = Rattle700mLibrary(WORK_DIR)
    rows = TextRows(CHAT_ROWS_PATH)

    receipt = {
        "host": platform.node(),
        "cpu_model": next(
            (ln.split(":", 1)[1].strip() for ln in Path("/proc/cpuinfo").read_text().splitlines() if ln.startswith("model name")),
            platform.processor(),
        ),
        "torch_version": torch.__version__,
        "omp_wait_policy": os.environ.get("OMP_WAIT_POLICY", ""),
        "artifacts_sha256": {
            "rattle_700m_infer_proved.so": sha256_file(WORK_DIR / "rattle_700m_infer_proved.so"),
            "librattle_700m_avx2.so": sha256_file(WORK_DIR / "librattle_700m_avx2.so"),
            "rattle_700m_avx2.c": sha256_file(WORK_DIR / "rattle_700m_avx2.c"),
            "rattle_700m_model.py": sha256_file(WORK_DIR / "rattle_700m_model.py"),
            "chat_rows_v2.pt": sha256_file(CHAT_ROWS_PATH),
            "proposals.json": sha256_file(PROPOSALS_PATH),
        },
        "gate_checks": run_exhaustive_gate_checks(lib),
        "unit_checks": {},
        "by_threads": {"2": {"reasoning": {}, "chat": {}}, "8": {"reasoning": {}, "chat": {}}},
        "parity": {},
        "selfopt_admission": {},
    }
    save_receipt(receipt)

    # Part B: Direct batch LM head & KV rollback unit checks
    for mode in ("fp32", "f16c", "q8"):
        receipt["unit_checks"][mode] = run_batch_ar_and_rollback_unit_checks(mode, threads=8)
    save_receipt(receipt)

    # Part C & D: PyTorch baselines (serial + live speed/fast.py Rattle spec) at t=2 and t=8
    for th in (2, 8):
        pt_res = bench_pytorch_arms(th, rows, lib)
        receipt["by_threads"][str(th)]["reasoning"].update(pt_res["reasoning"])
        receipt["by_threads"][str(th)]["chat"].update(pt_res["chat"])
        save_receipt(receipt)

    # Rattle AVX2 modes (1 model loaded at a time, tested across t=2 and t=8!)
    mode_specs = [
        ("fp32", None, "fp32", False),
        ("f16c", None, "f16c", True),
        ("q8", "f16c", "q8_f16ar", False),
        ("q8", None, "q8", True),
    ]
    receipt["pack_elapsed_s"] = {}
    for mode, ar_mode, tag, run_chat in mode_specs:
        r_res = bench_rattle_mode(mode, ar_mode, tag, [2, 8], rows, run_chat=run_chat)
        receipt["pack_elapsed_s"][tag] = r_res["pack_elapsed_s"]
        for th_s, data in r_res["by_threads"].items():
            receipt["by_threads"][th_s]["reasoning"].update(data["reasoning"])
            receipt["by_threads"][th_s]["chat"].update(data["chat"])
        save_receipt(receipt)

    # Compute parity & speedups & proved self-opt admission
    for th_s in ("2", "8"):
        reas = receipt["by_threads"][th_s]["reasoning"]
        ref_items = reas["pytorch_serial"]["items"]
        base_s = reas["pytorch_serial"]["total_s"]
        pt_spec_s = reas["pytorch_rattle_spec"]["total_s"]

        p_summary = {}
        for arm_name, arm in reas.items():
            exact_vs_pt = sum(1 for a, b in zip(arm["items"], ref_items) if a["id_digest"] == b["id_digest"])
            tok_exact = sum(
                a["tokens"] for a, b in zip(arm["items"], ref_items) if a["id_digest"] == b["id_digest"]
            )
            arm["exact_prompts_vs_pytorch_serial"] = f"{exact_vs_pt}/{len(ref_items)}"
            arm["exact_tokens_vs_pytorch_serial"] = f"{tok_exact}/{reas['pytorch_serial']['total_tokens']}"
            arm["speedup_vs_pytorch_serial"] = round(base_s / arm["total_s"], 2) if arm["total_s"] > 0 else 0.0
            arm["speedup_vs_pytorch_rattle_spec"] = round(pt_spec_s / arm["total_s"], 2) if arm["total_s"] > 0 else 0.0

            # Also check spec vs own-mode serial self-parity!
            if arm_name.endswith("_spec") and arm_name != "pytorch_rattle_spec":
                ser_name = arm_name[:-5] + "_serial"
                if ser_name in reas:
                    self_match = sum(
                        1 for a, b in zip(arm["items"], reas[ser_name]["items"])
                        if a["id_digest"] == b["id_digest"]
                    )
                    arm["self_parity_vs_serial"] = f"{self_match}/{len(ref_items)}"
                    arm["spec_speedup_over_own_serial"] = round(reas[ser_name]["total_s"] / arm["total_s"], 2)
            p_summary[arm_name] = {
                "total_s": arm["total_s"],
                "avg_tok_s": arm["avg_tok_s"],
                "exact_vs_pt": arm["exact_prompts_vs_pytorch_serial"],
                "self_parity": arm.get("self_parity_vs_serial"),
                "vs_pt_serial": arm["speedup_vs_pytorch_serial"],
                "vs_pt_spec": arm["speedup_vs_pytorch_rattle_spec"],
                "vs_own_serial": arm.get("spec_speedup_over_own_serial"),
            }

        # Chat parity & speedups
        ch = receipt["by_threads"][th_s]["chat"]
        ch_ref = ch["pytorch_chat_serial"]["items"]
        ch_base_s = ch["pytorch_chat_serial"]["total_s"]
        ch_pt_spec_s = ch["pytorch_chat_rattle_spec"]["total_s"]
        ch_summary = {}
        for arm_name, arm in ch.items():
            exact_vs_pt = sum(1 for a, b in zip(arm["items"], ch_ref) if a["id_digest"] == b["id_digest"])
            arm["exact_prompts_vs_pytorch_chat_serial"] = f"{exact_vs_pt}/{len(ch_ref)}"
            arm["speedup_vs_pytorch_chat_serial"] = round(ch_base_s / arm["total_s"], 2) if arm["total_s"] > 0 else 0.0
            arm["speedup_vs_pytorch_chat_rattle_spec"] = round(ch_pt_spec_s / arm["total_s"], 2) if arm["total_s"] > 0 else 0.0
            if arm_name.endswith("_chat_spec"):
                ser_name = arm_name[:-10] + "_chat_serial"
                if ser_name in ch:
                    self_match = sum(
                        1 for a, b in zip(arm["items"], ch[ser_name]["items"])
                        if a["id_digest"] == b["id_digest"]
                    )
                    arm["self_parity_vs_serial"] = f"{self_match}/{len(ch_ref)}"
                    arm["spec_speedup_over_own_serial"] = round(ch[ser_name]["total_s"] / arm["total_s"], 2)
            ch_summary[arm_name] = {
                "total_s": arm["total_s"],
                "avg_tok_s": arm["avg_tok_s"],
                "exact_vs_pt": arm["exact_prompts_vs_pytorch_chat_serial"],
                "self_parity": arm.get("self_parity_vs_serial"),
                "vs_pt_chat_serial": arm["speedup_vs_pytorch_chat_serial"],
                "vs_pt_chat_spec": arm["speedup_vs_pytorch_chat_rattle_spec"],
                "vs_own_serial": arm.get("spec_speedup_over_own_serial"),
            }

        receipt["parity"][th_s] = {"reasoning": p_summary, "chat": ch_summary}

        # Proved self-opt admission on exact-parity reasoning candidates
        exact_cands = ["pytorch_serial", "pytorch_rattle_spec", "rattle_fp32_serial", "rattle_fp32_spec", "rattle_f16c_serial", "rattle_f16c_spec"]
        g_ok = [1 if reas[c]["exact_prompts_vs_pytorch_serial"] == f"{len(ref_items)}/{len(ref_items)}" else 0 for c in exact_cands]
        ns_list = [int(reas[c]["total_s"] * 1e9) for c in exact_cands]
        win_idx = lib.selfopt_select(g_ok, ns_list)
        admitted = lib.selfopt_admit_winner(win_idx, g_ok[win_idx], ns_list[win_idx], ns_list[0])
        receipt["selfopt_admission"][f"t{th_s}_exact_parity"] = {
            "candidates": exact_cands,
            "gate_ok": g_ok,
            "winner_idx": win_idx,
            "winner": exact_cands[win_idx],
            "admitted_vs_pytorch_serial": admitted,
            "speedup_vs_pytorch_serial": reas[exact_cands[win_idx]]["speedup_vs_pytorch_serial"],
        }

        all_cands = exact_cands + ["rattle_q8_f16ar_serial", "rattle_q8_f16ar_spec", "rattle_q8_serial", "rattle_q8_spec"]
        g_ok_all = [1] * len(all_cands)
        ns_all = [int(reas[c]["total_s"] * 1e9) for c in all_cands]
        win_all = lib.selfopt_select(g_ok_all, ns_all)
        adm_all = lib.selfopt_admit_winner(win_all, 1, ns_all[win_all], ns_all[0])
        receipt["selfopt_admission"][f"t{th_s}_all_modes"] = {
            "candidates": all_cands,
            "winner_idx": win_all,
            "winner": all_cands[win_all],
            "admitted_vs_pytorch_serial": adm_all,
            "speedup_vs_pytorch_serial": reas[all_cands[win_all]]["speedup_vs_pytorch_serial"],
        }

    receipt["peak_rss_mb"] = rss_mb()
    receipt["total_benchmark_elapsed_s"] = round(time.perf_counter() - t_all, 2)
    save_receipt(receipt)

    print("\n=== SUMMARY ===", flush=True)
    print(json.dumps(receipt["parity"], indent=2), flush=True)
    print("SELFOPT:", json.dumps(receipt["selfopt_admission"], indent=2), flush=True)
    print(f"Peak RSS: {receipt['peak_rss_mb']} MB | Total elapsed: {receipt['total_benchmark_elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
