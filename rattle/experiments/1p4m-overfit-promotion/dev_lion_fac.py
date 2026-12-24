
import ctypes as C, math, pathlib, time, torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(4); torch.set_num_interop_threads(1)
DATA_DIR = pathlib.Path("/var/tmp/dyadic-source-repro.AtVAkn")
tr = torch.tensor(list((DATA_DIR/"train-6201.u8").read_bytes()), dtype=torch.long)
ho = torch.tensor(list((DATA_DIR/"heldout.u8").read_bytes()), dtype=torch.long)
S = 64
n_tr = (len(tr)-1)//S; tr_x = torch.stack([tr[i*S:i*S+S] for i in range(n_tr)]); tr_y = torch.stack([tr[i*S+1:i*S+S+1] for i in range(n_tr)])
n_ho = (len(ho)-1)//S; ho_x = torch.stack([ho[i*S:i*S+S] for i in range(n_ho)]); ho_y = torch.stack([ho[i*S+1:i*S+S+1] for i in range(n_ho)])
dev_x, dev_y = ho_x[:n_ho//2], ho_y[:n_ho//2]
lib = C.CDLL("/mnt/geth-vol1/agy-rattle-1p4m-overfit-promotion-20261224/librattle_stable_opt.so")
lib.rattle_adamw_hoisted_clip_step.argtypes = [C.c_void_p]*4 + [C.c_uint64] + [C.c_float]*8; lib.rattle_adamw_hoisted_clip_step.restype = C.c_uint64
lib.rattle_lion_clip_step.argtypes = [C.c_void_p]*3 + [C.c_uint64] + [C.c_float]*5; lib.rattle_lion_clip_step.restype = C.c_uint64
lib.rattle_factored_2d_clip_step.argtypes = [C.c_void_p]*4 + [C.c_uint64]*2 + [C.c_float]*6; lib.rattle_factored_2d_clip_step.restype = C.c_uint64
lib.rattle_lr_schedule_bounded.argtypes = [C.c_uint64]*5; lib.rattle_lr_schedule_bounded.restype = C.c_uint64

class Block(nn.Module):
    def __init__(self, d=192, nh=6):
        super().__init__()
        self.ln1 = nn.LayerNorm(d); self.qkv = nn.Linear(d, 3*d, bias=False); self.proj = nn.Linear(d, d, bias=False)
        self.ln2 = nn.LayerNorm(d); self.fc1 = nn.Linear(d, 4*d); self.fc2 = nn.Linear(4*d, d)
        self.nh = nh; self.hd = d//nh
    def forward(self, x):
        B, T, C_ = x.shape
        q, k, v = self.qkv(self.ln1(x)).chunk(3, dim=-1)
        y = F.scaled_dot_product_attention(q.view(B,T,self.nh,self.hd).transpose(1,2), k.view(B,T,self.nh,self.hd).transpose(1,2), v.view(B,T,self.nh,self.hd).transpose(1,2), is_causal=True)
        x = x + self.proj(y.transpose(1,2).contiguous().view(B,T,C_))
        return x + self.fc2(F.gelu(self.fc1(self.ln2(x))))

class M(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok = nn.Embedding(256, 192); self.pos = nn.Embedding(S, 192)
        nn.init.normal_(self.tok.weight, 0, 0.02); nn.init.normal_(self.pos.weight, 0, 0.02)
        self.blocks = nn.ModuleList([Block() for _ in range(3)]); self.ln_f = nn.LayerNorm(192)
        self.head = nn.Linear(192, 256, bias=False); self.head.weight = self.tok.weight
    def forward(self, idx):
        x = self.tok(idx) + self.pos(torch.arange(idx.shape[1]))
        for b in self.blocks: x = b(x)
        return self.head(self.ln_f(x))

@torch.no_grad()
def eval_bpb(m):
    m.eval(); v = F.cross_entropy(m(dev_x).reshape(-1,256), dev_y.reshape(-1)).item()/math.log(2.0); m.train(); return v

for kind, lrp, lrf, wd in [("lion", 1000, 100, 0.10), ("lion", 600, 60, 0.10), ("factored", 3000, 300, 0.05)]:
    torch.manual_seed(9510); m = M(); ps = list(m.parameters())
    st = [(torch.zeros_like(p),) if kind=="lion" else (("2d", torch.zeros(p.shape[0]), torch.zeros(p.shape[1])) if p.ndim==2 and p.shape[0]>=3 and p.shape[1]>=3 else ("1d", torch.zeros_like(p), torch.zeros_like(p))) for p in ps]
    rng = torch.Generator().manual_seed(9510007)
    t0 = time.perf_counter(); curve = []
    for step in range(1, 129):
        lr = lib.rattle_lr_schedule_bounded(step, 24, 128, lrp, lrf) * 1e-6
        idx = torch.randint(0, n_tr, (8,), generator=rng)
        for p in ps: p.grad = None
        F.cross_entropy(m(tr_x[idx]).reshape(-1,256), tr_y[idx].reshape(-1)).backward()
        gn = math.sqrt(sum(float(p.grad.detach().pow(2).sum()) for p in ps))
        gs = min(1.0, 1.0 / max(gn, 1e-12))
        bc1 = 1.0/(1.0 - 0.9**step); bc2 = 1.0/math.sqrt(1.0 - 0.999**step)
        with torch.no_grad():
            for p, s in zip(ps, st):
                g = p.grad.contiguous()
                if kind == "lion":
                    assert lib.rattle_lion_clip_step(p.data_ptr(), g.data_ptr(), s[0].data_ptr(), p.numel(), lr, 0.9, 0.99, wd, gs) == p.numel()
                elif s[0] == "2d":
                    assert lib.rattle_factored_2d_clip_step(p.data_ptr(), g.data_ptr(), s[1].data_ptr(), s[2].data_ptr(), p.shape[0], p.shape[1], lr, 0.999, 1e-8, wd, bc2, gs) == p.numel()
                else:
                    assert lib.rattle_adamw_hoisted_clip_step(p.data_ptr(), g.data_ptr(), s[1].data_ptr(), s[2].data_ptr(), p.numel(), lr, 0.9, 0.999, 1e-8, wd, bc1, bc2, gs) == p.numel()
        if step in (64, 128): curve.append((step, round(eval_bpb(m), 4)))
    print(f"DEV9510 {kind:8s} lr={lrp}e-6->{lrf}e-6 wd={wd} | {time.perf_counter()-t0:.2f}s | curve={curve}", flush=True)
