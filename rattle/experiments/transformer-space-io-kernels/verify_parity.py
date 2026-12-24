#!/usr/bin/env python3
import ctypes, hashlib, math, pathlib as P, torch, torch.nn.functional as F
from rattle_tf_autograd import load_cpu_lib, RattleRMSNormCPU, RattleReLU2RMSNormCPU, RattleQKNormRoPECPU

root = P.Path(__file__).resolve().parent
lib = load_cpu_lib(root / "tf_kernels.so")
torch.manual_seed(20261224)

# 1. RMSNorm fwd+bwd parity
x = torch.randn(32, 512, requires_grad=True)
g = (torch.randn(512) * 0.5 + 1.0).requires_grad_(True)
dy = torch.randn(32, 512)
y_ref = x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6) * g
y_ref.backward(dy)
x2, g2 = x.detach().clone().requires_grad_(True), g.detach().clone().requires_grad_(True)
y_rat = RattleRMSNormCPU.apply(x2, g2, lib, 1e-6)
y_rat.backward(dy)
assert float((y_rat - y_ref).abs().max()) < 1e-5
assert float((x2.grad - x.grad).abs().max()) < 1e-4
assert float((g2.grad - g.grad).abs().max()) < 2e-4

# 2. Fused ReLU^2 -> RMSNorm fwd+bwd parity
u = torch.randn(32, 1024, requires_grad=True)
gu = (torch.randn(1024) * 0.5 + 1.0).requires_grad_(True)
dyu = torch.randn(32, 1024)
s = F.relu(u).square()
yu_ref = s * torch.rsqrt(s.float().pow(2).mean(-1, keepdim=True) + 1e-6) * gu
yu_ref.backward(dyu)
u2, gu2 = u.detach().clone().requires_grad_(True), gu.detach().clone().requires_grad_(True)
yu_rat = RattleReLU2RMSNormCPU.apply(u2, gu2, lib, 1e-6)
yu_rat.backward(dyu)
assert float((yu_rat - yu_ref).abs().max()) < 2e-5
assert float((u2.grad - u.grad).abs().max()) < 2e-4
assert float((gu2.grad - gu.grad).abs().max()) < 3e-4

# 3. Fused QK-Norm + RoPE fwd+bwd parity
B, H, T, HD = 2, 4, 64, 128
scale = math.sqrt(HD)
f_freq = 10000.0 ** (-torch.arange(0, HD, 2).float() / HD)
ang = torch.arange(T).float()[:, None] * f_freq[None]
cos_tab, sin_tab = ang.cos().contiguous(), ang.sin().contiguous()
q = torch.randn(B, H, T, HD, requires_grad=True)
dyq = torch.randn(B, H, T, HD)
def rope_ref(t_in):
    x1, x2_ = t_in[..., ::2], t_in[..., 1::2]
    return torch.stack([x1 * cos_tab - x2_ * sin_tab, x1 * sin_tab + x2_ * cos_tab], -1).flatten(-2)
yq_ref = rope_ref(F.normalize(q, dim=-1) * scale)
yq_ref.backward(dyq)
q2 = q.detach().clone().requires_grad_(True)
yq_rat = RattleQKNormRoPECPU.apply(q2, cos_tab, sin_tab, scale, lib)
yq_rat.backward(dyq)
assert float((yq_rat - yq_ref).abs().max()) < 2e-5
assert float((q2.grad - q.grad).abs().max()) < 2e-4

# 4. Verify emit_tf_ptx.so deterministically reproduces tf_kernels_sm75.ptx
emit = ctypes.CDLL(str(root / "emit_tf_ptx.so"))
emit.emit_tf_kernels_sm75_ptx.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
emit.emit_tf_kernels_sm75_ptx.restype = ctypes.c_int64
buf = ctypes.create_string_buffer(65536)
n = emit.emit_tf_kernels_sm75_ptx(buf, 65536)
assert n > 0
got_bytes = buf.raw[:n]
exp_bytes = (root / "tf_kernels_sm75.ptx").read_bytes()
assert got_bytes == exp_bytes
assert hashlib.sha256(got_bytes).hexdigest() == "aaed5439e8c59623099ac84629247bf1176955c852a901c368fe545db6e56f04"
print("ALL_VERIFY_PARITY_PASS ptx_bytes=", n)
