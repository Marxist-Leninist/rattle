#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Standalone loader for the AGILLM-3 700M Pure-Rattle Chat Preference RL LoRA adapter
(`adapter_arm*.pt`), compatible with `@dot-rattle-trainer-20261227` blind 30-item eval
and `@claude-dory-autonomy-search-1227` multi-turn `User: ...\\nAssistant:` format."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from tokenizers import Tokenizer

CHAT_REF_DIR = Path("/workspace/claude-opus56-chat700m-20261227")


def load_rattle_chat_rl_model(
    adapter_path: str | Path,
    device: str = "cuda",
    dtype: Optional[torch.dtype] = None,
    ref_dir: str | Path = CHAT_REF_DIR,
):
    ref_dir = Path(ref_dir)
    if str(ref_dir) not in sys.path:
        sys.path.insert(0, str(ref_dir))
    from cm import Body, EOS
    from lazy_pt import Checkpoint, strip

    if dtype is None:
        dtype = torch.float16 if device.startswith("cuda") else torch.float32

    ckpt_data = torch.load(str(adapter_path), map_location="cpu", weights_only=True)
    base_url = ckpt_data["base_url"]
    rank = int(ckpt_data["rank"])
    alpha = int(ckpt_data["alpha"])
    head_rank = int(ckpt_data["head_rank"])

    ck = Checkpoint(base_url)
    o = ck.obj
    src = o["weights"] if isinstance(o.get("weights"), dict) and "core" in o["weights"] else o
    fp = lambda k, t: (t.float() if (".ln" in k or k.startswith("ln.")) else t.to(dtype))
    core = ck.load(strip(src["core"]), fp)
    ar = ck.load(strip(src["ar"]), fp)
    body = Body(core, ar, dev=device, dtype=dtype, rank=rank, alpha=alpha, head_rank=head_rank, alibi=0.0)
    del core, ar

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
