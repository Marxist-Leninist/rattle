# Copyright 2026 Open Rattle contributors
# SPDX-License-Identifier: Apache-2.0
"""Reorder complete sequences across 16 updates, preserving labels and every token in a window."""
WIDTH = 16

def coordinates(step, start, end, width=WIDTH):
    """One-based step, first mixed step, last training step. Leave any incomplete tail in source order."""
    if any(type(x) is not int for x in (step, start, end, width)) or width!=WIDTH or not (1<=start<=end and 1<=step<=end):
        raise ValueError("invalid cursor")
    block, j = divmod(step-start, width)
    first = start + width * block
    if step < start or first+width-1 > end:
        return [(step, i) for i in range(width)]
    return [(first+i, (j+i) % width) for i in range(width)]

def can_switch(old, new, micro, step, start, approved):
    """Change row order only on an approved, complete optimizer and row-window boundary."""
    if any(type(x) is not int for x in (old,new,micro,step,start)):
        return False
    return approved is True and 0 <= old < new and micro == 0 and 0 < start <= step + 1 and (step+1-start)%WIDTH == 0

class MixRows:
    """Stateless cursor, one immutable source window cached. The source must support indexed reads."""
    def __init__(self, source, start, end):
        coordinates(start,start,end)
        self.source,self.start,self.end = source,start,end
        self.cache = None
    def fetch(self, step):
        import torch
        order = coordinates(step,self.start,self.end)
        first = order[0][0]
        if first == order[-1][0]:
            return self.source.fetch(step)
        if self.cache is None or self.cache[0]!=first:
            window = [self.source.fetch(first+i) for i in range(WIDTH)]
            data = torch.stack([x for x,_ in window])
            if data.ndim!=4 or data.shape[1]*data.shape[2]!=WIDTH:
                raise ValueError("expected sixteen sequences per optimizer step")
            self.cache = (first,data.flatten(1,2),data.shape[1:],window[-1][1])
        base,data,shape,marks = self.cache
        # The marks describe source documents read through the end of this window, including prefetched rows.
        rows = torch.stack([data[s-base,i] for s,i in order]).view(shape)
        return rows,marks
