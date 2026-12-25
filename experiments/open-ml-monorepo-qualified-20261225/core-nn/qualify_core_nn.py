import ctypes as C, json, pathlib, torch

P = pathlib.Path(__file__).parent
lib = C.CDLL(str(P / 'libcore_nn.so'))
VP, U, F = C.c_void_p, C.c_uint64, C.c_float

lib.rattle_gemm_fwd.argtypes = [VP, VP, VP, U, U, U]; lib.rattle_gemm_fwd.restype = U
lib.rattle_gemm_bwd.argtypes = [VP, VP, VP, VP, VP, U, U, U]; lib.rattle_gemm_bwd.restype = U
lib.rattle_rmsnorm_fwd.argtypes = [VP, VP, VP, VP, U, U, F]; lib.rattle_rmsnorm_fwd.restype = U
lib.rattle_rmsnorm_bwd.argtypes = [VP, VP, VP, VP, VP, VP, U, U]; lib.rattle_rmsnorm_bwd.restype = U
lib.rattle_softmax_fwd.argtypes = [VP, VP, U, U]; lib.rattle_softmax_fwd.restype = U
lib.rattle_softmax_bwd.argtypes = [VP, VP, VP, U, U]; lib.rattle_softmax_bwd.restype = U
lib.rattle_xent_fwd_bwd.argtypes = [VP, VP, VP, VP, U, U]; lib.rattle_xent_fwd_bwd.restype = U
lib.rattle_adamw_step.argtypes = [VP, VP, VP, VP, U, F, F, F, F, F, F, F]; lib.rattle_adamw_step.restype = U

ptr = lambda t: VP(t.data_ptr())
torch.manual_seed(20261225)
report = {}

# 1. GEMM fwd + bwd across multiple aligned and unaligned shapes
max_e = 0.0
for (M, K, N) in [(1, 1, 1), (7, 13, 19), (16, 32, 24), (33, 64, 65), (64, 128, 96)]:
    A = torch.randn(M, K, requires_grad=True)
    B = torch.randn(K, N, requires_grad=True)
    dC = torch.randn(M, N)
    Y = torch.empty(M, N); dA = torch.empty(M, K); dB = torch.empty(K, N)
    assert lib.rattle_gemm_fwd(ptr(A), ptr(B), ptr(Y), M, K, N) == 1
    assert lib.rattle_gemm_bwd(ptr(A), ptr(B), ptr(dC), ptr(dA), ptr(dB), M, K, N) == 1
    ref = A @ B; ref.backward(dC)
    for got, exp in [(Y, ref.detach()), (dA, A.grad), (dB, B.grad)]:
        e = (got - exp).abs().max().item()
        max_e = max(max_e, e)
        assert torch.allclose(got, exp, atol=2e-4, rtol=1e-4), (M, K, N, e)
report['gemm_fwd_bwd'] = {'shapes': 5, 'max_abs_err': max_e, 'ok': True}

# 2. RMSNorm fwd + bwd
max_e = 0.0
for (R, D) in [(1, 8), (17, 64), (32, 128), (64, 256)]:
    X = torch.randn(R, D, requires_grad=True)
    W = torch.randn(D, requires_grad=True)
    dY = torch.randn(R, D)
    Y = torch.empty(R, D); rstd = torch.empty(R); dX = torch.empty(R, D); dW = torch.empty(D)
    eps = 1e-5
    assert lib.rattle_rmsnorm_fwd(ptr(X), ptr(W), ptr(Y), ptr(rstd), R, D, eps) == 1
    assert lib.rattle_rmsnorm_bwd(ptr(X), ptr(W), ptr(rstd), ptr(dY), ptr(dX), ptr(dW), R, D) == 1
    ref = X * torch.rsqrt(X.pow(2).mean(dim=-1, keepdim=True) + eps) * W
    ref.backward(dY)
    for got, exp in [(Y, ref.detach()), (dX, X.grad), (dW, W.grad)]:
        e = (got - exp).abs().max().item()
        max_e = max(max_e, e)
        assert torch.allclose(got, exp, atol=2e-5, rtol=2e-5), (R, D, e)
report['rmsnorm_fwd_bwd'] = {'shapes': 4, 'max_abs_err': max_e, 'ok': True}

# 3. Softmax fwd + bwd
max_e = 0.0
for (R, D) in [(1, 5), (16, 64), (32, 257), (64, 512)]:
    X = (torch.randn(R, D) * 5.0).detach().requires_grad_(True)
    dY = torch.randn(R, D)
    Y = torch.empty(R, D); dX = torch.empty(R, D)
    assert lib.rattle_softmax_fwd(ptr(X), ptr(Y), R, D) == 1
    assert lib.rattle_softmax_bwd(ptr(Y), ptr(dY), ptr(dX), R, D) == 1
    ref = torch.softmax(X, dim=-1); ref.backward(dY)
    for got, exp in [(Y, ref.detach()), (dX, X.grad)]:
        e = (got - exp).abs().max().item()
        max_e = max(max_e, e)
        assert torch.allclose(got, exp, atol=2e-5, rtol=2e-5), (R, D, e)
report['softmax_fwd_bwd'] = {'shapes': 4, 'max_abs_err': max_e, 'ok': True}

# 4. Cross-Entropy fwd + bwd
max_e = 0.0
for (R, V) in [(1, 10), (16, 256), (64, 1024)]:
    L = (torch.randn(R, V) * 4.0).detach().requires_grad_(True)
    T = torch.randint(0, V, (R,), dtype=torch.int64)
    dL = torch.empty(R, V); loss_out = torch.empty(1)
    assert lib.rattle_xent_fwd_bwd(ptr(L), ptr(T), ptr(dL), ptr(loss_out), R, V) == 1
    ref_loss = torch.nn.functional.cross_entropy(L, T)
    ref_loss.backward()
    e_l = abs(loss_out.item() - ref_loss.item())
    e_g = (dL - L.grad).abs().max().item()
    max_e = max(max_e, e_l, e_g)
    assert e_l < 2e-5 and torch.allclose(dL, L.grad, atol=2e-5, rtol=2e-5), (R, V, e_l, e_g)
report['xent_fwd_bwd'] = {'shapes': 3, 'max_abs_err': max_e, 'ok': True}

# 5. AdamW multi-step parity against torch.optim.AdamW
N = 4096
p_ref = torch.randn(N, requires_grad=True)
p_rat = p_ref.detach().clone()
m_rat = torch.zeros(N); v_rat = torch.zeros(N)
opt = torch.optim.AdamW([p_ref], lr=3e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.05)
max_e = 0.0
for step in range(1, 6):
    g = torch.randn(N)
    p_ref.grad = g.clone()
    opt.step()
    bc1_inv = 1.0 / (1.0 - 0.9 ** step)
    bc2_inv = 1.0 / (1.0 - 0.999 ** step)
    assert lib.rattle_adamw_step(ptr(p_rat), ptr(g), ptr(m_rat), ptr(v_rat), N, 3e-3, 0.9, 0.999, 1e-8, 0.05, bc1_inv, bc2_inv) == 1
    e = (p_rat - p_ref.detach()).abs().max().item()
    max_e = max(max_e, e)
    assert torch.allclose(p_rat, p_ref.detach(), atol=1e-6, rtol=1e-5), (step, e)
report['adamw_5steps'] = {'n': N, 'steps': 5, 'max_abs_err': max_e, 'ok': True}

# 6. Malformed geometry / out-of-bounds target controls
t1 = torch.ones(4); t2 = torch.ones(4); bad_t = torch.tensor([999], dtype=torch.int64); out1 = torch.full((1,), 77.0)
rejected = 0
if lib.rattle_gemm_fwd(ptr(t1), ptr(t2), ptr(t2), 0, 4, 4) == 0: rejected += 1
if lib.rattle_rmsnorm_fwd(ptr(t1), ptr(t2), ptr(t2), ptr(out1), 1, 4, -1.0) == 0: rejected += 1
if lib.rattle_xent_fwd_bwd(ptr(t1), ptr(bad_t), ptr(t2), ptr(out1), 1, 4) == 0 and out1.item() == 77.0: rejected += 1
if lib.rattle_adamw_step(ptr(t1), ptr(t2), ptr(t1), ptr(t2), 0, 1e-3, 0.9, 0.999, 1e-8, 0.01, 1.0, 1.0) == 0: rejected += 1
assert rejected == 4
report['rejected_invalid_controls'] = rejected

print(json.dumps(report, indent=2))
