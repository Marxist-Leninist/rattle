#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Standalone loader for the AGILLM-3 700M Pure-Rattle Chat Preference RL LoRA adapters
(supports both Stage-1 `adapter_arm*.pt` and Stage-2 residual `adapter_stage2_*.pt`),
compatible with `@dot-rattle-trainer-20261227` blind 30-item eval and
`@claude-dory-autonomy-search-1227` multi-turn `User: ...\\nAssistant:` format."""
from __future__ import annotations

import argparse
import gc
import hashlib
import sys
from pathlib import Path
from typing import Dict, List, Optional

import torch
from tokenizers import Tokenizer

CHAT_REF_DIR = Path("/workspace/claude-opus56-chat700m-20261227")


def _fold_lora_into_base(body, stage1_path: Path, expected_sha256: Optional[str] = None) -> int:
    actual_sha = hashlib.sha256(stage1_path.read_bytes()).hexdigest()
    if expected_sha256 and actual_sha != expected_sha256:
        raise ValueError(
            f"Stage-1 adapter SHA256 mismatch for {stage1_path}: "
            f"got {actual_sha}, expected {expected_sha256}"
        )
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
    return folded


def load_rattle_chat_rl_model(
    adapter_path: str | Path,
    device: str = "cuda",
    dtype: Optional[torch.dtype] = None,
    ref_dir: str | Path = CHAT_REF_DIR,
    stage1_path: Optional[str | Path] = None,
):
    ref_dir = Path(ref_dir)
    if str(ref_dir) not in sys.path:
        sys.path.insert(0, str(ref_dir))
    from cm import Body
    from lazy_pt import Checkpoint, strip

    if dtype is None:
        dtype = torch.float16 if device.startswith("cuda") else torch.float32

    adapter_path = Path(adapter_path)
    ckpt_data = torch.load(str(adapter_path), map_location="cpu", weights_only=True)
    base_url = ckpt_data["base_url"]
    rank = int(ckpt_data["rank"])
    alpha = int(ckpt_data["alpha"])
    head_rank = int(ckpt_data["head_rank"])

    ck = Checkpoint(base_url)
    o = ck.obj
    src = o["weights"] if isinstance(o.get("weights"), dict) and "core" in o["weights"] else o
    fp = lambda k, t: (t.float() if (".ln" in k or k.startswith("ln.")) else t.to(dtype)).to(device)
    core = ck.load(strip(src["core"]), fp, workers=2)
    ar = ck.load(strip(src["ar"]), fp, workers=2)
    gc.collect()
    body = Body(core, ar, dev=device, dtype=dtype, rank=rank, alpha=alpha, head_rank=head_rank, alibi=0.0)
    del core, ar
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    if ckpt_data.get("schema") == "agillm3-700m-rattle-chat-rl-stage2-lora-v1":
        s1 = Path(stage1_path) if stage1_path else (adapter_path.parent / "adapter_arm1_sft_control.pt")
        _fold_lora_into_base(body, s1, expected_sha256=ckpt_data.get("stage1_sft_adapter_sha256"))

    lora_sd = {k: v.float().to(device) for k, v in ckpt_data["lora_state"].items()}
    body.lora.load_state_dict(lora_sd, strict=True)
    tok = Tokenizer.from_file(str(ref_dir / "tokenizer.json"))
    return body, tok, ckpt_data.get("meta", {})


@torch.no_grad()
def reply(
    body,
    tok: Tokenizer,
    prompt_text: str,
    history: Optional[List[Dict[str, str]]] = None,
    max_new: int = 48,
) -> str:
    parts = []
    for turn in (history or []):
        role = "User" if turn.get("role") == "user" else "Assistant"
        parts.append(f"{role}: {turn.get('text', '')}")
    parts.append(f"User: {prompt_text}\nAssistant:")
    full_prompt = "\n".join(parts)

    ids = tok.encode(full_prompt, add_special_tokens=False).ids[-512:]
    nl_ids = set(tok.encode("\n", add_special_tokens=False).ids)
    cache = {}
    x = torch.tensor([ids], device=body.dev, dtype=torch.long)
    h = body.hidden(x, cache=cache)
    out_ids = []
    for _ in range(max_new):
        lg = body.logits(h[:, -1:, :])[:, 0, :].float()
        nxt = int(lg.argmax(-1).item())
        if nxt == 1 or (nxt in nl_ids and len(out_ids) > 0):
            break
        out_ids.append(nxt)
        h = body.hidden(torch.tensor([[nxt]], device=body.dev, dtype=torch.long), cache=cache)
    return tok.decode(out_ids).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--stage1", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--prompt", default="hi")
    args = ap.parse_args()
    body, tok, meta = load_rattle_chat_rl_model(args.adapter, device=args.device, stage1_path=args.stage1)
    print("META:", meta)
    print("PROMPT:", args.prompt)
    print("REPLY:", repr(reply(body, tok, args.prompt)))


if __name__ == "__main__":
    main()
