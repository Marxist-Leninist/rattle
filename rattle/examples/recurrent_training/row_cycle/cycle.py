# Copyright 2026 Open Rattle contributors
# SPDX-License-Identifier: Apache-2.0
"""Cycle fixed supplemental IDs through balanced groups without advancing the base stream."""
import hashlib,json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
GROUPS=((1,0,12,2,3,13,14,15),(4,5,8,7,6,9,10,11))
# Position in the 16-row list means 2 * step_within_block + original supplemental slot.
INDEX={p:(g,i) for g,v in enumerate(GROUPS) for i,p in enumerate(v)}


def require(valid, message):
    if not valid:
        raise ValueError(message)


def check_build():
    def digest(p):
        return hashlib.sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
    record=json.loads((ROOT/'receipt.json').read_bytes())
    require(digest(ROOT/'src/main.rt')==record['source_sha256'], "rank program drift")
    require(digest(ROOT/'proofs/Lib.antt')==record['proof_sha256'], "proof environment drift")
    require(record['contracts']==6 and len(record['negative'])==6 and all(v['status']!=0 for v in record['negative']),
            "incomplete qualifier")
    require(record['table']==[[(p-i)%8 for p in range(8)]for i in range(8)], "unexpected inverse table")
    require(sorted(INDEX)==list(range(16)), "row missing from groups")
    return tuple(tuple(row)for row in record['table'])


TABLE=check_build()


def source_ids(step, size=6000):
    """One-based absolute optimizer step, including any preceding checkpoint steps."""
    require(type(step)is int and 1<=step<=4294967295, "invalid optimizer step")
    require(type(size)is int and 16<=size<=2**32 and size%16==0, "need complete 16-row blocks")
    epoch,offset=divmod((step-1)*2,size)
    origin,pos=divmod(offset,16)
    rows=[]
    for place in (pos,pos+1):
        group,rank=INDEX[place]
        src=GROUPS[group][TABLE[epoch%8][rank]]
        rows.append(origin*16+src)
    return tuple(rows)


def route(step, ids, weights, supplement, masks, *, schedule, answer_weight=1.35):
    """Use the previous aligned row exchange after selecting this visit's supplemental IDs.

    ids and weights are the fresh groups of four rows for the supplied step.
    Only the two supplemental rows are replaced before the original permutation.
    This is a separate, optional data recipe. Pin it when resuming.
    """
    import torch
    import math
    require(tuple(ids.shape)==tuple(weights.shape)==(4,4,513),"wrong input shape")
    require(ids.dtype==torch.long and weights.dtype==torch.float32, "wrong batch dtype")
    require(supplement.ndim==2 and supplement.shape==masks.shape and supplement.shape[1]==513, "wrong table shape")
    require(supplement.dtype==torch.long and masks.dtype in (torch.bool,torch.uint8), "wrong table dtype")
    require(ids.device==weights.device==supplement.device==masks.device, "different devices")
    require(type(answer_weight)in (float,int) and math.isfinite(answer_weight) and 0<answer_weight<=torch.finfo(weights.dtype).max,
            "invalid answer weight")
    rows=source_ids(step,supplement.shape[0])
    # Work on new tensors. The caller's ordered source and mask are never modified.
    out=ids.clone(); scale=weights.clone()
    for i,r in enumerate(rows):
        mask=masks[r]
        if mask.dtype==torch.uint8:
            require(not bool((mask>1).any()),"expected a binary answer mask")
        out[i,3].copy_(supplement[r])
        scale[i,3].fill_(1.).masked_fill_(mask.bool(),answer_weight)
    return schedule.route(step,out,scale)
