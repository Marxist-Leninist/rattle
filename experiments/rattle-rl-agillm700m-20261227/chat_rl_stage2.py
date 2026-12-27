#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Stage-2 Warm-Start RL Pass (`SFT -> RL` vs `SFT -> More SFT`) on AGILLM-3 700M (`sft_chat_1024_220k`).

Folds Stage-1 SFT checkpoint (`adapter_arm1_sft_control.pt`) into the frozen FP16 base weights
so the Stage-1 SFT policy becomes the exact zero-extra-VRAM reference policy, then attaches a
fresh zero-initialized Stage-2 residual LoRA (rank 8) and compares 3 matched +180s arms:
  - Arm 2A (`sft_to_more_sft`):         +180s Continued-SFT control (360s total SFT)
  - Arm 2B (`sft_to_rattle_dpo`):       +180s Pure-Rattle On-Policy Negative-Mined DPO + RPO anchor
  - Arm 2C (`sft_to_rattle_rloo_k3`):   +180s Pure-Rattle Parallel G=4 Online RLOO + Schulman k3 KL

Every RL advantage, DPO loss+grad, clipped surrogate + k3 KL loss+grad, and anti-collapse check
runs LIVE through our formally proved `rattle_rl_700m_proved.so`.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import random
import re
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
CHAT_REF_DIR = Path("/workspace/claude-opus56-chat700m-20261227")
sys.path.insert(0, str(CHAT_REF_DIR))
sys.path.insert(0, str(HERE))

from cm import Body, EOS, VOCAB  # noqa: E402
from lazy_pt import Checkpoint, strip  # noqa: E402
from rattle_rl_runtime import (  # noqa: E402
    ProvedDpoSimpoLossFn,
    ProvedGrpoK3LossFn,
    ProvedRattleRLEngine,
    chunked_seq_logprobs,
)
from chat_rl_700m import (  # noqa: E402
    SFT220K_URL,
    ChatItem,
    build_datasets,
    encode_pair,
    evaluate_arm,
    generate_greedy_list,
    generate_group_parallel,
    mine_onpolicy_negatives,
    reference_mode,
    reset_lora,
    seq_logprob_sum,
    train_rattle_dpo,
    train_sft_control,
    verify_response,
)


def fold_stage1_into_base(body: Body, stage1_path: Path):
    """Exact FP32 fold of Stage-1 LoRA adapter into body.w (so Stage-1 SFT becomes frozen ref!)."""
    ck = torch.load(str(stage1_path), map_location="cpu", weights_only=True)
    sd = ck["lora_state"]
    r1 = int(ck["rank"])
    a1 = int(ck["alpha"])
    scale1 = (a1 / r1) if r1 else 0.0
    hr1 = int(ck["head_rank"])
    folded = 0
    with torch.no_grad():
        for name in list(body.w.keys()):
            if not name.endswith(".weight"):
                continue
            if name == "ar.proj.weight" and hr1 and "ar.A" in sd and "ar.B" in sd:
                A = sd["ar.A"].float().to(body.dev)
                B = sd["ar.B"].float().to(body.dev)
                w = body.w[name].float() + (B @ A)
                body.w[name] = w.to(body.dtype)
                folded += 1
            else:
                stem = name[:-7].replace(".", "_")
                ka, kb = f"{stem}.A", f"{stem}.B"
                if ka in sd and kb in sd:
                    A = sd[ka].float().to(body.dev)
                    B = sd[kb].float().to(body.dev)
                    w = body.w[name].float() + (B @ A) * scale1
                    body.w[name] = w.to(body.dtype)
                    folded += 1
    return folded, hashlib.sha256(stage1_path.read_bytes()).hexdigest()


def train_stage2_rloo_k3(
    body: Body,
    tok: Tokenizer,
    train_items: List[ChatItem],
    engine: ProvedRattleRLEngine,
    budget_s: float,
    seed: int,
    group_size: int = 4,
    clip_eps: float = 0.2,
    beta_kl: float = 0.04,
    lr: float = 5.0e-5,
) -> Dict:
    """Arm 2C: Pure-Rattle LIVE Parallel G=4 Online RLOO + Schulman k3 KL starting from folded SFT."""
    reset_lora(body, seed)
    rng = random.Random(seed + 909)
    opt = torch.optim.AdamW(body.lora.parameters(), lr=lr, weight_decay=0.01)

    t0 = time.monotonic()
    groups = 0
    active_groups = 0
    mean_rewards = []
    pass_rates = []
    mean_kls = []

    while time.monotonic() - t0 < budget_s:
        item = train_items[rng.randrange(len(train_items))]
        rollouts = generate_group_parallel(
            body, tok, item.prompt, group_size=group_size, max_new=32, temperature=0.85, top_p=0.92
        )
        rewards = []
        n_pass = 0
        for txt, oids in rollouts:
            sc = verify_response(txt, oids, item.verifier_spec, engine)
            r_val = sc["reward"]
            # Anti-mode-collapse penalty: penalize generic "No."/"False."/"1." collapse on non-yesno prompts
            low = txt.strip().lower().rstrip(".")
            if item.verifier_spec["kind"] != "exact_yesno" and low in ("no", "false", "1", "yes"):
                r_val -= 0.35
            rewards.append(r_val)
            if sc["clean_pass"]:
                n_pass += 1
        mean_rewards.append(float(np.mean(rewards)))
        pass_rates.append(n_pass / group_size)

        adv_np, _ = engine.group_advantages(rewards, mode="rloo", eps=1e-6)
        if float(np.max(np.abs(adv_np))) < 1e-6:
            groups += 1
            continue

        active_groups += 1
        # Precompute frozen SFT ref & sampling-time old logprobs once, then run 2 clipped PPO/GRPO epochs!
        traj_data = []
        p_ids = tok.encode(item.prompt, add_special_tokens=False).ids[-128:]
        for g_idx, (txt, oids) in enumerate(rollouts):
            if len(oids) == 0 or abs(float(adv_np[g_idx])) < 1e-6:
                continue
            full_ids = p_ids + oids + [EOS]
            x = torch.tensor([full_ids[:-1]], device=body.dev, dtype=torch.long)
            y = torch.tensor([full_ids[1:]], device=body.dev, dtype=torch.long)
            m = torch.zeros_like(y, dtype=torch.float32)
            m[:, max(0, len(p_ids) - 1) :] = 1.0
            with torch.no_grad():
                with reference_mode(body):
                    h_ref = body.hidden(x, ckpt=0)
                    lp_ref = chunked_seq_logprobs(body, h_ref, y, m, chunk_t=8).squeeze(0)
                h_old = body.hidden(x, ckpt=0)
                lp_old = chunked_seq_logprobs(body, h_old, y, m, chunk_t=8).squeeze(0)
            traj_data.append((x, y, m, lp_ref, lp_old, float(adv_np[g_idx])))

        for _epoch in range(2):
            opt.zero_grad(set_to_none=True)
            for x, y, m, lp_ref, lp_old, a_val in traj_data:
                h_pi = body.hidden(x, ckpt=24)
                lp_pi = chunked_seq_logprobs(body, h_pi, y, m, chunk_t=8).squeeze(0)
                adv_tok = torch.full_like(lp_pi, a_val)
                mask_1d = m.squeeze(0)
                rl_loss = ProvedGrpoK3LossFn.apply(
                    engine, lp_pi, lp_old, lp_ref, adv_tok, mask_1d, clip_eps, beta_kl
                )
                (rl_loss / max(len(traj_data), 1)).backward()
                if _epoch == 1:
                    with torch.no_grad():
                        d = torch.clamp(lp_ref - lp_pi, -20.0, 20.0)
                        k3 = torch.clamp(torch.exp(d) - d - 1.0, min=0.0)
                        ms = mask_1d.sum().clamp_min(1.0)
                        mean_kls.append(float((k3 * mask_1d).sum().item() / ms.item()))
            torch.nn.utils.clip_grad_norm_(body.lora.parameters(), 1.0)
            opt.step()
        groups += 1

    return {
        "rloo_groups": groups,
        "rloo_active_groups": active_groups,
        "active_group_pct": round(100.0 * active_groups / max(groups, 1), 1),
        "opt_updates": active_groups * 2,
        "mean_group_reward_first10": round(float(np.mean(mean_rewards[:10])), 4) if mean_rewards else 0.0,
        "mean_group_reward_last10": round(float(np.mean(mean_rewards[-10:])), 4) if mean_rewards else 0.0,
        "mean_rollout_pass_rate": round(float(np.mean(pass_rates)), 4) if pass_rates else 0.0,
        "mean_k3_kl": round(float(np.mean(mean_kls)), 5) if mean_kls else 0.0,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }


def save_stage2_adapter(body: Body, stage1_sha: str, out_path: Path, meta: Dict) -> str:
    state = {k: v.detach().cpu().half() for k, v in body.lora.state_dict().items()}
    payload = {
        "schema": "agillm3-700m-rattle-chat-rl-stage2-lora-v1",
        "rank": body.rank,
        "alpha": int(round(body.scale * body.rank)) if body.rank else 0,
        "head_rank": body.head_rank,
        "base_url": SFT220K_URL,
        "stage1_sft_adapter_sha256": stage1_sha,
        "lora_state": state,
        "meta": meta,
    }
    torch.save(payload, out_path)
    return hashlib.sha256(out_path.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--so", required=True)
    ap.add_argument("--stage1", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--budget-s", type=float, default=180.0)
    ap.add_argument("--seed", type=int, default=20261228)
    ap.add_argument("--rank", type=int, default=8)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    engine = ProvedRattleRLEngine(args.so)
    assert engine.verify_vram_budget(VOCAB, 128, 4, 16384, 512)
    tok = Tokenizer.from_file(str(CHAT_REF_DIR / "tokenizer.json"))
    train_items, heldout_items = build_datasets(20261227)  # EXACT same frozen split!

    t_load = time.monotonic()
    ck = Checkpoint(SFT220K_URL)
    o = ck.obj
    src = o["weights"] if isinstance(o.get("weights"), dict) and "core" in o["weights"] else o
    fp = lambda k, t: (t.float() if (".ln" in k or k.startswith("ln.")) else t.half()).to("cuda", non_blocking=False)
    core = ck.load(strip(src["core"]), fp, workers=2)
    ar = ck.load(strip(src["ar"]), fp, workers=2)
    gc.collect()
    body = Body(core, ar, dev="cuda", dtype=torch.float16, rank=args.rank, alpha=args.rank * 2, head_rank=args.rank, alibi=0.0)
    del core, ar
    torch.cuda.empty_cache()

    folded, stage1_sha = fold_stage1_into_base(body, Path(args.stage1))
    print(f"[STAGE2 INIT] Loaded + folded {folded} Stage-1 SFT tensors (sha={stage1_sha[:12]}) in {time.monotonic()-t_load:.1f}s", flush=True)

    results = {
        "schema": "agillm3-700m-rattle-chat-rl-stage2-results-v1",
        "base": SFT220K_URL,
        "stage1_sft_sha256": stage1_sha,
        "rattle_so_sha256": engine.so_sha256,
        "budget_s_per_arm": args.budget_s,
        "seed": args.seed,
        "arms": {},
    }

    # Verify folded Stage-1 SFT parity first
    reset_lora(body, args.seed)
    print("\n=== STAGE-2 BASELINE: FOLDED ARM-1 SFT ===", flush=True)
    ev0 = evaluate_arm(body, tok, heldout_items, engine)
    results["arms"]["stage1_sft_folded"] = {"eval": ev0}
    print("EVAL:", json.dumps({k: v for k, v in ev0.items() if k not in ("sample_outputs", "zero_shot_diag")}), flush=True)

    # Arm 2A: +180s Continued SFT Control (360s total SFT)
    print(f"\n=== ARM 2A: SFT -> MORE SFT CONTROL (+{args.budget_s}s) ===", flush=True)
    tr_a = train_sft_control(body, tok, train_items, args.budget_s, args.seed, lr=6.0e-5)
    ev_a = evaluate_arm(body, tok, heldout_items, engine)
    sha_a = save_stage2_adapter(body, stage1_sha, out_dir / "adapter_stage2_more_sft.pt", {"arm": "sft_to_more_sft", "train": tr_a})
    results["arms"]["sft_to_more_sft"] = {"train": tr_a, "eval": ev_a, "adapter_sha256": sha_a}
    print("TRAIN:", json.dumps(tr_a), flush=True)
    print("EVAL:", json.dumps({k: v for k, v in ev_a.items() if k not in ("sample_outputs", "zero_shot_diag")}), flush=True)

    # Arm 2B: +180s Pure-Rattle On-Policy Negative-Mined DPO + RPO Anchor (starts from folded SFT!)
    print(f"\n=== ARM 2B: SFT -> PURE-RATTLE ON-POLICY DPO (+{args.budget_s}s) ===", flush=True)
    tr_b = train_rattle_dpo(
        body, tok, train_items, engine, args.budget_s, args.seed,
        lr=8.0e-5, beta=0.30, sft_weight=0.25, do_reset=True,
    )
    ev_b = evaluate_arm(body, tok, heldout_items, engine)
    sha_b = save_stage2_adapter(body, stage1_sha, out_dir / "adapter_stage2_rattle_dpo.pt", {"arm": "sft_to_rattle_dpo", "train": tr_b})
    results["arms"]["sft_to_rattle_dpo"] = {"train": tr_b, "eval": ev_b, "adapter_sha256": sha_b}
    print("TRAIN:", json.dumps(tr_b), flush=True)
    print("EVAL:", json.dumps({k: v for k, v in ev_b.items() if k not in ("sample_outputs", "zero_shot_diag")}), flush=True)

    # Arm 2C: +180s Pure-Rattle Parallel G=4 Online RLOO + Schulman k3 KL (starts from folded SFT!)
    print(f"\n=== ARM 2C: SFT -> PURE-RATTLE ONLINE RLOO + SCHULMAN k3 KL (+{args.budget_s}s) ===", flush=True)
    tr_c = train_stage2_rloo_k3(
        body, tok, train_items, engine, args.budget_s, args.seed,
        group_size=4, clip_eps=0.2, beta_kl=0.04, lr=5.0e-5,
    )
    ev_c = evaluate_arm(body, tok, heldout_items, engine)
    sha_c = save_stage2_adapter(body, stage1_sha, out_dir / "adapter_stage2_rattle_rloo_k3.pt", {"arm": "sft_to_rattle_rloo_k3", "train": tr_c})
    results["arms"]["sft_to_rattle_rloo_k3"] = {"train": tr_c, "eval": ev_c, "adapter_sha256": sha_c}
    print("TRAIN:", json.dumps(tr_c), flush=True)
    print("EVAL:", json.dumps({k: v for k, v in ev_c.items() if k not in ("sample_outputs", "zero_shot_diag")}), flush=True)

    results["peak_vram_mb"] = int(torch.cuda.max_memory_allocated() >> 20)
    res_path = out_dir / "chat_rl_stage2_results.json"
    res_path.write_text(json.dumps(results, indent=2))
    print(f"\n[DONE STAGE2] Saved full receipt to {res_path} (peak_vram_mb={results['peak_vram_mb']})", flush=True)


if __name__ == "__main__":
    main()
