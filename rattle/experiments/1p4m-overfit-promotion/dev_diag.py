#!/usr/bin/env python3
"""Dev-only (seed 9510) timing & longer-run LR/overfitting diagnosis on 1.394M-param 3-layer Transformer."""
import hashlib, json, math, pathlib, time
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(4)
torch.set_num_interop_threads(1)

DATA_DIR = pathlib.Path("/var/tmp/dyadic-source-repro.AtVAkn")
tr_raw = (DATA_DIR / "train-6201.u8").read_bytes()
ho_raw = (DATA_DIR / "heldout.u8").read_bytes()
SEQ_LEN = 64
tr = torch.tensor(list(tr_raw), dtype=torch.long)
ho = torch.tensor(list(ho_raw), dtype=torch.long)
# Split heldout into dev (first half, 54 seqs) and locked test (second half, 54 seqs) so dev tuning never peeks at test!
n_tr = (len(tr) - 1) // SEQ_LEN
tr_x = torch.stack([tr[i*SEQ_LEN:i*SEQ_LEN+SEQ_LEN] for i in range(n_tr)])
tr_y = torch.stack([tr[i*SEQ_LEN+1:i*SEQ_LEN+SEQ_LEN+1] for i in range(n_tr)])
n_ho = (len(ho) - 1) // SEQ_LEN
ho_x = torch.stack([ho[i*SEQ_LEN:i*SEQ_LEN+SEQ_LEN] for i in range(n_ho)])
ho_y = torch.stack([ho[i*SEQ_LEN+1:i*SEQ_LEN+SEQ_LEN+1] for i in range(n_ho)])
dev_x, dev_y = ho_x[:n_ho//2], ho_y[:n_ho//2]

class Block(nn.Module):
    def __init__(self, d, nh, drop):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3*d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.ln2 = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, 4*d)
        self.fc2 = nn.Linear(4*d, d)
        self.drop = nn.Dropout(drop)
        self.nh = nh; self.hd = d // nh
    def forward(self, x):
        B, T, C_ = x.shape
        q, k, v = self.qkv(self.ln1(x)).chunk(3, dim=-1)
        q = q.view(B, T, self.nh, self.hd).transpose(1, 2)
        k = k.view(B, T, self.nh, self.hd).transpose(1, 2)
        v = v.view(B, T, self.nh, self.hd).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=self.drop.p if self.training else 0.0)
        x = x + self.drop(self.proj(y.transpose(1, 2).contiguous().view(B, T, C_)))
        x = x + self.drop(self.fc2(F.gelu(self.fc1(self.ln2(x)))))
        return x

class Transformer1p4M(nn.Module):
    def __init__(self, d=192, nl=3, nh=6, drop=0.0):
        super().__init__()
        self.tok = nn.Embedding(256, d)
        self.pos = nn.Embedding(SEQ_LEN, d)
        nn.init.normal_(self.tok.weight, 0.0, 0.02)
        nn.init.normal_(self.pos.weight, 0.0, 0.02)
        self.drop = nn.Dropout(drop)
        self.blocks = nn.ModuleList([Block(d, nh, drop) for _ in range(nl)])
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, 256, bias=False)
        self.head.weight = self.tok.weight
    def forward(self, idx):
        B, T = idx.shape
        x = self.drop(self.tok(idx) + self.pos(torch.arange(T)))
        for b in self.blocks: x = b(x)
        return self.head(self.ln_f(x))

@torch.no_grad()
def eval_bpb(m, x, y):
    m.eval()
    v = F.cross_entropy(m(x).reshape(-1, 256), y.reshape(-1)).item() / math.log(2.0)
    m.train()
    return v

def run_dev(label, lr_peak, lr_min, warmup, steps, wd, clip, drop):
    torch.manual_seed(9510)
    m = Transformer1p4M(drop=drop)
    opt = torch.optim.AdamW(m.parameters(), lr=lr_peak, weight_decay=wd)
    rng = torch.Generator().manual_seed(9510007)
    t0 = time.perf_counter()
    curve = []
    best = 1e9
    for st in range(1, steps + 1):
        if warmup > 0 and st <= warmup:
            lr = lr_peak * (st / warmup)
        elif lr_min < lr_peak:
            prog = (st - warmup) / max(1, steps - warmup)
            lr = lr_min + 0.5 * (lr_peak - lr_min) * (1.0 + math.cos(math.pi * prog))
        else:
            lr = lr_peak
        for g in opt.param_groups: g["lr"] = lr
        idx = torch.randint(0, n_tr, (8,), generator=rng)
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(m(tr_x[idx]).reshape(-1, 256), tr_y[idx].reshape(-1))
        loss.backward()
        if clip > 0:
            torch.nn.utils.clip_grad_norm_(m.parameters(), clip)
        opt.step()
        if st in (32, 64, 128, 192, 256):
            db = eval_bpb(m, dev_x, dev_y)
            best = min(best, db)
            curve.append((st, round(db, 4), round(loss.item()/math.log(2.0), 4)))
    dt = time.perf_counter() - t0
    reg = round(curve[-1][1] - best, 4)
    print(f"{label:32s} | {dt:5.2f}s ({dt/steps*1000:4.1f}ms/st) | best_dev={best:.4f} final={curve[-1][1]:.4f} reg=+{reg:.4f} | curve={curve}", flush=True)

for label, lrp, lrm, wu, wd, cl, dr in [
    ("baseline_const_lr12e-3_noclip", 0.012, 0.012, 0,  0.01, 0.0, 0.0),
    ("baseline_const_lr6e-3_noclip",  0.006, 0.006, 0,  0.01, 0.0, 0.0),
    ("fix_cos_lr3e-3_wd05_clip1_d0",  0.003, 0.0003, 24, 0.05, 1.0, 0.0),
    ("fix_cos_lr3e-3_wd05_clip1_d10", 0.003, 0.0003, 24, 0.05, 1.0, 0.10),
    ("fix_cos_lr4e-3_wd10_clip1_d10", 0.004, 0.0004, 24, 0.10, 1.0, 0.10),
]:
    run_dev(label, lrp, lrm, wu, 256, wd, cl, dr)
