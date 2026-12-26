#!/usr/bin/env python3
"""Small CPU byte-LM training experiment. Python 3.10+ and torch only."""
import argparse
import copy
import hashlib
import json
import math
import random
import statistics
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

L, B, H, HEADS = 64, 3, 24, 2
FF, EXPERTS, TOP, BLOCKS, PASSES = 32, 4, 2, 4, 2
WINDOW = 16
SEEDS = [15321, 15322, 15323]
ARMS = {
    "FULL+State+Delta": (False, True, False),
    "WIN+State": (True, False, False),
    "WIN+State+Delta": (True, True, False),
    "BETA25+State+Delta": (False, True, True),
    "WIN+BETA25+State+Delta": (True, True, True),
}
BASE = next(iter(ARMS))


import subprocess

REV = "73cc210410241a149c566c9ee19438c51b4326e3"
FILES = {
    "BY_HAND": "ace4e587a2dd86b6827d9bec20b37fa95a9b1118de51d7c2130bb193359aea68",
    "GUIDE": "65aba9960d27423a93f83d6cc9e3b211f6c6e9d5c50b6aff6aa08c4c3d519490",
    "MACROS": "2961a01fe9469090ae5724beacb16074b13b331a2a158e665de8d34fe1c1d83d",
    "REFERENCE": "612e849fb5d5f546a192e9f1a13b76b964a4dc7116c4cd6373153925c4ae6b15",
    "THREAT_MODEL": "d7aae08216743c8837a4b8ab37800c2b7d0306ff9edbb18875b43ff57a990ee9",
    "THREAT_MODEL_DETAILS": "14ce90a2b2947c695261d6e83fd7f55c48234e0b778d651a7886df5a9f4a6407",
}


def rows(buf):
    return [buf[i:i+L+1] for i in range(0, len(buf)-L, L+1)]


def load_docs(repo):
    docs = {}
    for name, digest in FILES.items():
        path = f'rattle/docs/{name}.md'
        buf = subprocess.check_output(['git', '-C', str(repo), 'show', f'{REV}:{path}'])
        if hashlib.sha256(buf).hexdigest() != digest:
            raise RuntimeError('Unexpected document ' + name)
        docs[name] = buf
    held = docs.pop('GUIDE')
    forbidden = {held[i:i+32] for i in range(len(held)-31)}
    all_train = [r for buf in docs.values() for r in rows(buf)]
    clean = [r for r in all_train if not any(r[i:i+32] in forbidden for i in range(L+2-32))]
    train = list(dict.fromkeys(clean))
    valid = list(dict.fromkeys(rows(held)))
    random.Random(990176).shuffle(valid)
    test = valid[:84]
    if len(train) < B*192 or len(test) != 84 or set(train) & set(test):
        raise RuntimeError('Invalid split')
    return train, torch.tensor([list(row) for row in test], dtype=torch.long), {
        'revision': REV, 'path': 'rattle/docs/', 'sha256': FILES, 'held_out': 'GUIDE',
        'raw_training_chunks': len(all_train), 'rejected_for_32byte_overlap': len(all_train)-len(clean),
        'deduplicated_training_chunks': len(train), 'test_chunks': len(test),
    }


def data(seed, count):
    source = TRAIN.copy()
    random.Random(seed).shuffle(source)
    return torch.tensor([list(r) for r in source[:count]], dtype=torch.long)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1 = nn.LayerNorm(H)
        self.qkv = nn.Linear(H, 3*H, bias=False)
        self.out = nn.Linear(H, H, bias=False)
        self.ln2 = nn.LayerNorm(H)
        self.w = nn.Linear(H, EXPERTS, bias=False)
        self.d = nn.Linear(H, EXPERTS, bias=False)
        # The final expert is always active. All expert outputs are computed densely.
        self.up = nn.Linear(H, FF*(EXPERTS+1), bias=False)
        self.down = nn.Parameter(torch.randn(EXPERTS+1, FF, H) / math.sqrt(3*FF))

    def forward(self, x, prev, mask, delta):
        n = x.shape[0]
        q, k, v = self.qkv(self.ln1(x)).view(n, L, 3, HEADS, H//HEADS).permute(2,0,3,1,4)
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + self.out(attn.transpose(1, 2).reshape(n, L, H))
        state = self.ln2(x)
        logits = self.w(state)
        if delta and prev is not None:
            logits = logits + self.d(state - prev)
        vals, idx = logits.topk(TOP, dim=-1)
        weights = torch.zeros_like(logits).scatter(-1, idx, vals.softmax(-1))
        mid = F.silu(self.up(state)).view(n*L, EXPERTS+1, FF)
        outs = torch.bmm(mid.transpose(0, 1), self.down).transpose(0, 1)
        mixed = (outs[:, :EXPERTS] * weights.view(n*L, EXPERTS, 1)).sum(dim=1)
        return x + (outs[:, -1] + mixed).view(n, L, H), state


class LM(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(256, H)
        self.pos = nn.Parameter(torch.randn(1, L, H) * .1)
        self.blocks = nn.ModuleList(Block() for _ in range(BLOCKS))
        self.head = nn.Sequential(nn.LayerNorm(H), nn.Linear(H, 256))
        i = torch.arange(L)
        lag = i[:, None] - i[None, :]
        self.register_buffer('full', lag >= 0)
        self.register_buffer('win', (lag >= 0) & (lag < WINDOW))

    def forward(self, tokens, settings):
        window, delta, beta = settings
        x = initial = self.emb(tokens) + self.pos
        history = [None]*BLOCKS
        for p in range(PASSES):
            if beta:
                x = .75*x + .25*initial
            for i, layer in enumerate(self.blocks):
                local = window and (i+1) % 4 != 0
                x, history[i] = layer(x, history[i], self.win if local else self.full, delta)
        return self.head(x)


def loss(net, rows, settings):
    return F.cross_entropy(net(rows[:, :-1], settings).flatten(0, 1), rows[:, 1:].flatten())


def step(net, opt, batch, settings):
    opt.zero_grad(set_to_none=True)
    err = loss(net, batch, settings)
    err.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
    opt.step()


@torch.no_grad()
def bpb(net, test, settings):
    return statistics.mean(loss(net, chunk, settings).item() for chunk in test.split(12)) / math.log(2)


def signature(net):
    h = hashlib.sha256()
    for p in net.parameters():
        h.update(bytes(p.detach().contiguous().view(torch.uint8).flatten().tolist()))
    return h.hexdigest()


def optimizer(net):
    return torch.optim.AdamW(net.parameters(), lr=.003, weight_decay=.01, foreach=True)


def checks():
    torch.manual_seed(74)
    test = data(331, B)
    model = LM()
    if int(model.win[-1].sum()) != WINDOW or bool(model.full[0,1]):
        raise RuntimeError("Bad mask")
    for settings in ARMS.values():
        net = copy.deepcopy(model)
        tokens = test[:, :-1]
        changed = tokens.clone()
        changed[:, L//2:] = (changed[:, L//2:] + 1) % 256
        with torch.no_grad():
            prefix = net(tokens, settings)[:, :L//2]
            torch.testing.assert_close(prefix, net(changed, settings)[:, :L//2], rtol=0, atol=0)
        opt = optimizer(net)
        step(net, opt, test, settings)
        for block in net.blocks:
            if block.w.weight.grad.abs().sum() == 0:
                raise RuntimeError("Missing state gradient")
            dg = block.d.weight.grad
            if (dg is not None and dg.abs().sum() > 0) != settings[1]:
                raise RuntimeError("Unexpected delta gradient")
        step(net, opt, test, settings)
    return sum(p.numel() for p in model.parameters())


def paired(seed, steps, seconds, test):
    torch.manual_seed(seed)
    init = LM()
    nets = {a: copy.deepcopy(init) for a in ARMS}
    opts = {a: optimizer(n) for a, n in nets.items()}
    if len({signature(n) for n in nets.values()}) != 1:
        raise RuntimeError("Mismatched initial weights")
    source = data(seed+775, B*(len(TRAIN)//B))
    if set(map(tuple, source.tolist())) & set(map(tuple, test.tolist())):
        raise RuntimeError("Train and test overlap")
    batches = source.view(-1, B, L+1)
    clock = dict.fromkeys(ARMS, 0.0)
    by_tokens, by_time, previous = {}, {}, {}
    curves = {a: {} for a in ARMS}
    shuffle = random.Random(seed+99)
    for i, batch in enumerate(batches, 1):
        order = list(ARMS)
        shuffle.shuffle(order)
        for a in order:
            if a in by_time and a in by_tokens:
                continue
            t = time.perf_counter()
            step(nets[a], opts[a], batch, ARMS[a])
            clock[a] += time.perf_counter() - t
            if a not in by_time:
                if clock[a] <= seconds:
                    # Snapshot outside the timed interval. No update crossing the budget counts.
                    previous[a] = (i, clock[a], copy.deepcopy(nets[a].state_dict()))
                else:
                    if a not in previous:
                        raise RuntimeError("No completed training update inside time budget")
                    by_time[a] = (*previous.pop(a), clock[a])
            if i in (steps//4, steps//2):
                curves[a][str(i)] = bpb(nets[a], test, ARMS[a])
            if i == steps:
                by_tokens[a] = (i, clock[a], copy.deepcopy(nets[a].state_dict()))
        if len(by_time) == len(by_tokens) == len(ARMS):
            break
    if len(by_time) != len(ARMS):
        raise RuntimeError("Increase available batches to reach time cutoff")
    result = {}
    for a, model in nets.items():
        result[a] = {}
        for kind, checkpoint in [('tokens', by_tokens[a]), ('time', by_time[a])]:
            i, elapsed, state, *cross = checkpoint
            model.load_state_dict(state)
            score = bpb(model, test, ARMS[a])
            if not math.isfinite(score):
                raise RuntimeError("Nonfinite evaluation")
            values = dict(steps=i, tokens=i*B*L, seconds=elapsed, bpb=score)
            if cross:
                values['crossing_seconds'] = cross[0]
            result[a][kind] = values
    return dict(seed=seed, initial_sha256=signature(init), trials=result, earlier_bpb=curves)


def rank(results):
    rows = []
    for arm in ARMS:
        info = dict(arm=arm)
        ratios = []
        for budget in ('tokens', 'time'):
            trials = [seed['trials'] for seed in results]
            vals = [t[arm][budget] for t in trials]
            info[budget+'_bpb'] = statistics.mean(v['bpb'] for v in vals)
            info[budget+'_mean_steps'] = statistics.mean(v['steps'] for v in vals)
            diffs = [v['bpb'] - t[BASE][budget]['bpb'] for v, t in zip(vals, trials)]
            info[budget+'_paired_deltas'] = diffs
            ratios.extend(v['bpb'] / t[BASE][budget]['bpb'] for v, t in zip(vals, trials))
        info['index'] = 100*statistics.mean(ratios)
        rows.append(info)
    return sorted(rows, key=lambda r: r['index'])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--steps', type=int, default=192)
    parser.add_argument('--seconds', type=float, default=5.0)
    parser.add_argument('--output', type=Path, default=Path('longer.json'))
    parser.add_argument('--repo', type=Path, required=True)
    cfg = parser.parse_args()
    if cfg.output.exists() or not (4 <= cfg.steps <= 512 and cfg.steps % 4 == 0 and cfg.seconds > 0):
        raise ValueError("Use a fresh output, 4..512 steps divisible by four and positive time")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    global TRAIN
    TRAIN, test, split = load_docs(cfg.repo)
    if len(TRAIN) < cfg.steps*B:
        raise RuntimeError('Too few examples for requested training budget')
    params = checks()
    receipt = dict(data=split, torch=str(torch.__version__), device='cpu', threads=1, parameters=params,
                   source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   seeds=SEEDS, seq_len=L, batch=B, hidden=H, heads=HEADS, expert_width=FF,
                   physical_loop_blocks=BLOCKS, passes=PASSES, window=WINDOW, routed=EXPERTS,
                   top_k=TOP, always_active=1, dense_flanks=0, vocab=256,
                   test_targets=test.shape[0]*L, test_sha256=hashlib.sha256(bytes(test.flatten().tolist())).hexdigest(),
                   causal_checks=5, router_gradient_checks=5, fixed_steps=cfg.steps,
                   fixed_tokens=cfg.steps*B*L, fixed_seconds=cfg.seconds, runs=[])
    print("Checks passed. Starting train.", flush=True)
    for seed in SEEDS:
        result = paired(seed, cfg.steps, cfg.seconds, test)
        receipt['runs'].append(result)
        print(json.dumps(result), flush=True)
    receipt["ranking"] = rank(receipt["runs"])
    cfg.output.write_text(json.dumps(receipt, indent=2, allow_nan=False)+'\n')
    print("Complete", flush=True)


if __name__ == '__main__':
    main()
