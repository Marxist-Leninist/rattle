"""Extended Rattle-emitted PTX v2 kernels on CUDA Driver (sm_75).
Includes original 7 DiffusionBlocks kernels plus 5 new FP32 stability & mixture kernels:
  - db_gpu_stable_edm_weight
  - db_gpu_finite_norm_sq
  - db_gpu_scale_clamp
  - db_gpu_scaled_log_softmax
  - db_gpu_mix_logprobs
"""
import ctypes as C
import math
import pathlib
import torch

LIB = None
MODULE = None
CTX = None
FUN = {}
COUNT = {
    "linear_fwd_mac": 0,
    "linear_bwd_mac": 0,
    "blend_elements": 0,
    "euler_elements": 0,
    "attention_matmul_fwd_mac": 0,
    "attention_matmul_bwd_est_mac": 0,
    "linear_operand_bytes_logical": 0,
    "blend_operand_bytes_logical": 0,
    "stable_weight_elements": 0,
    "finite_norm_elements": 0,
    "scale_clamp_elements": 0,
    "mix_logprob_elements": 0,
}

ALL_KERNELS = (
    "db_gpu_fwd",
    "db_gpu_dx",
    "db_gpu_dw",
    "db_gpu_blend",
    "db_gpu_blend_backward",
    "db_gpu_euler",
    "db_gpu_mask",
    "db_gpu_stable_edm_weight",
    "db_gpu_finite_norm_sq",
    "db_gpu_scale_clamp",
    "db_gpu_scaled_log_softmax",
    "db_gpu_mix_logprobs",
)


def reset():
    for k in COUNT:
        COUNT[k] = 0


def need(x, m):
    if not x:
        raise RuntimeError(m)


def check(rc):
    if rc:
        raise RuntimeError("CUDA driver rc " + str(rc))


def load(path):
    global LIB, MODULE, CTX
    torch.cuda.init()
    need(torch.cuda.is_available(), "CUDA unavailable")
    torch.cuda.set_device(0)
    _anchor = torch.empty(1, device="cuda")
    torch.cuda.synchronize()
    LIB = C.CDLL("libcuda.so.1")
    u = C.c_uint
    p = C.c_void_p
    LIB.cuInit.argtypes = [u]
    LIB.cuModuleLoadData.argtypes = [C.POINTER(p), p]
    LIB.cuModuleGetFunction.argtypes = [C.POINTER(p), p, C.c_char_p]
    LIB.cuLaunchKernel.argtypes = [p, u, u, u, u, u, u, u, p, C.POINTER(p), C.POINTER(p)]
    for n in ("cuInit", "cuModuleLoadData", "cuModuleGetFunction", "cuLaunchKernel"):
        getattr(LIB, n).restype = C.c_int
    check(LIB.cuInit(0))
    LIB.cuCtxGetCurrent.argtypes = [C.POINTER(p)]
    LIB.cuCtxGetCurrent.restype = C.c_int
    ctx = p()
    check(LIB.cuCtxGetCurrent(C.byref(ctx)))
    need(bool(ctx.value), "Torch primary context absent")
    CTX = ctx
    LIB.cuCtxPushCurrent_v2.argtypes = [p]
    LIB.cuCtxPushCurrent_v2.restype = C.c_int
    LIB.cuCtxPopCurrent_v2.argtypes = [C.POINTER(p)]
    LIB.cuCtxPopCurrent_v2.restype = C.c_int
    b = pathlib.Path(path).read_bytes()
    need(len(b) < 65536 and b.startswith(b".version 7.5"), "PTX v2 identity")
    buf = C.create_string_buffer(b + b"\0")
    MODULE = p()
    check(LIB.cuModuleLoadData(C.byref(MODULE), C.cast(buf, p)))
    for n in ALL_KERNELS:
        f = p()
        check(LIB.cuModuleGetFunction(C.byref(f), MODULE, n.encode()))
        FUN[n] = f


def ptr(x, expected_dtype=torch.float32):
    need(x.device.type == "cuda" and x.is_contiguous() and x.dtype == expected_dtype, f"CUDA contiguous {expected_dtype} ABI")
    return C.c_uint64(x.data_ptr())


def u(x):
    need(type(x) is int and 0 <= x < 2**32, "u32 range")
    return C.c_uint32(x)


def f(x):
    return C.c_float(float(x))


def launch(name, n, args):
    need(type(n) is int and 0 < n <= 131072, f"grid scope {name} n={n}")
    grid = (n + 127) // 128
    a = (C.c_void_p * len(args))(*[C.cast(C.byref(v), C.c_void_p) for v in args])
    stream = C.c_void_p(torch.cuda.current_stream().cuda_stream)
    current = C.c_void_p()
    check(LIB.cuCtxGetCurrent(C.byref(current)))
    pushed = not bool(current.value)
    if pushed:
        check(LIB.cuCtxPushCurrent_v2(CTX))
    else:
        need(current.value == CTX.value, "different CUDA context")
    try:
        check(LIB.cuLaunchKernel(FUN[name], grid, 1, 1, 128, 1, 1, 0, stream, a, None))
    finally:
        if pushed:
            popped = C.c_void_p()
            check(LIB.cuCtxPopCurrent_v2(C.byref(popped)))
            need(popped.value == CTX.value, "context stack mismatch")


class RLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w):
        x = x.contiguous()
        w = w.contiguous()
        di = x.shape[-1]
        out = w.shape[0]
        r = x.numel() // di
        y = torch.empty((*x.shape[:-1], out), dtype=torch.float32, device=x.device)
        need(w.shape == (out, di) and 1 <= r <= 512 and 1 <= di <= 256 and 1 <= out <= 256, "projection shape")
        shape = [u(v) for v in (r, di, out, x.numel(), w.numel(), y.numel())]
        launch("db_gpu_fwd", y.numel(), [ptr(x), ptr(w), ptr(y)] + shape)
        ctx.save_for_backward(x, w)
        ctx.shape = (r, di, out)
        COUNT["linear_fwd_mac"] += r * di * out
        COUNT["linear_operand_bytes_logical"] += 4 * (x.numel() + w.numel() + y.numel())
        return y

    @staticmethod
    def backward(ctx, g):
        x, w = ctx.saved_tensors
        r, di, out = ctx.shape
        g = g.contiguous()
        gx = torch.empty_like(x)
        gw = torch.empty_like(w)
        shape = [u(v) for v in (r, di, out, x.numel(), w.numel(), g.numel())]
        launch("db_gpu_dx", gx.numel(), [ptr(g), ptr(w), ptr(gx)] + shape)
        launch("db_gpu_dw", gw.numel(), [ptr(g), ptr(x), ptr(gw)] + shape)
        COUNT["linear_bwd_mac"] += 2 * r * di * out
        COUNT["linear_operand_bytes_logical"] += 4 * (x.numel() + w.numel() + g.numel() + gx.numel() + gw.numel())
        return gx, gw


class Linear(torch.nn.Module):
    def __init__(self, di, do):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.empty(do, di))
        torch.nn.init.normal_(self.weight, std=0.02)

    def forward(self, x):
        # The pinned PTX accepts <=256 input/output dimensions. Split only
        # output rows of the same original weight parameter for W128 QKV.
        need(x.shape[-1] == self.weight.shape[1] and self.weight.shape[1] <= 256, "W128 input tile scope")
        if self.weight.shape[0] <= 256:
            return RLinearFn.apply(x, self.weight)
        need(self.weight.shape[0] <= 384, "W128 output tile scope")
        return torch.cat([RLinearFn.apply(x, w) for w in self.weight.split(256, dim=0)], dim=-1)


class BlendFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b, wa, wb):
        a = a.contiguous()
        b = b.contiguous()
        wa = wa.contiguous()
        wb = wb.contiguous()
        need(a.shape == b.shape and a.ndim >= 2 and wa.shape == (a.shape[0],) and wb.shape == wa.shape, "blend scope")
        z = torch.empty_like(a)
        n = a.numel()
        s = a[0].numel()
        launch("db_gpu_blend", n, [ptr(a), ptr(b), ptr(wa), ptr(wb), ptr(z), u(n), u(s)])
        ctx.save_for_backward(wa, wb)
        COUNT["blend_elements"] += n
        COUNT["blend_operand_bytes_logical"] += 12 * n
        return z

    @staticmethod
    def backward(ctx, g):
        wa, wb = ctx.saved_tensors
        g = g.contiguous()
        ga = torch.empty_like(g)
        gb = torch.empty_like(g)
        n = g.numel()
        s = g[0].numel()
        launch("db_gpu_blend_backward", n, [ptr(g), ptr(ga), ptr(wa), ptr(wb), ptr(gb), u(n), u(s)])
        COUNT["blend_elements"] += n
        COUNT["blend_operand_bytes_logical"] += 12 * n
        return ga, gb, None, None


def blend(a, b, wa, wb):
    return BlendFn.apply(a, b, wa, wb)


def euler(z, d, sigma, next_):
    z = z.contiguous()
    d = d.contiguous()
    o = torch.empty_like(z)
    need(z.shape == d.shape and 0 <= next_ <= sigma <= 80 and sigma > 0, "Euler scope")
    launch("db_gpu_euler", z.numel(), [ptr(z), ptr(d), ptr(o), u(z.numel()), f(sigma), f(next_)])
    COUNT["euler_elements"] += z.numel()
    return o


def mask(t):
    need(type(t) is int and 1 <= t <= 128, "mask t")
    a = torch.empty((2 * t, 2 * t), dtype=torch.uint8, device="cuda")
    launch("db_gpu_mask", a.numel(), [C.c_uint64(a.data_ptr()), u(t), u(a.numel())])
    return a.bool()


def stable_edm_weight(sigma, w_cap=16.0, sigma_data_sq=0.25):
    sigma = sigma.contiguous()
    need(sigma.ndim == 1 and 1 <= sigma.numel() <= 512, "stable_edm_weight shape")
    out = torch.empty_like(sigma)
    launch("db_gpu_stable_edm_weight", sigma.numel(), [ptr(sigma), ptr(out), u(sigma.numel()), f(w_cap), f(sigma_data_sq)])
    COUNT["stable_weight_elements"] += sigma.numel()
    return out


def finite_norm_sq(tensors):
    """GPU finite check + total L2 norm squared using Rattle PTX db_gpu_finite_norm_sq."""
    acc = torch.zeros(1, dtype=torch.float32, device="cuda")
    bad = torch.zeros(1, dtype=torch.int32, device="cuda")
    for t in tensors:
        if t is None:
            continue
        tc = t.contiguous().view(-1)
        n = tc.numel()
        if n == 0:
            continue
        for off in range(0, n, 131072):
            chunk = tc[off : off + 131072].contiguous()
            launch("db_gpu_finite_norm_sq", chunk.numel(), [ptr(chunk), ptr(acc), ptr(bad, torch.int32), u(chunk.numel())])
            COUNT["finite_norm_elements"] += chunk.numel()
    return float(acc.item()), int(bad.item())


def scale_clamp_(tensor, scale, max_abs=1e6):
    """In-place GPU bounded rescaling + finite clamp using db_gpu_scale_clamp."""
    tc = tensor.view(-1)
    need(tensor.is_contiguous(), "scale_clamp contiguous")
    n = tc.numel()
    for off in range(0, n, 131072):
        chunk = tc[off : off + 131072]
        launch("db_gpu_scale_clamp", chunk.numel(), [ptr(chunk), u(chunk.numel()), f(scale), f(max_abs)])
        COUNT["scale_clamp_elements"] += chunk.numel()


def scaled_log_softmax(logits, tau=1.0):
    """GPU temperature-scaled log_softmax over last dim V using db_gpu_scaled_log_softmax."""
    need(tau > 0 and math.isfinite(tau), "positive finite tau")
    x = logits.contiguous()
    v = x.shape[-1]
    rows = x.numel() // v
    need(1 <= rows <= 16384 and 1 <= v <= 512, "scaled_log_softmax bounds")
    out = torch.empty_like(x)
    launch("db_gpu_scaled_log_softmax", rows, [ptr(x), ptr(out), u(rows), u(v), f(1.0 / tau)])
    return out


def mix_logprobs(lp_stack):
    """GPU multi-sample log-probability mixture: log((1/M) * sum_m exp(lp_m)).
    lp_stack: contiguous FP32 CUDA tensor of shape [M, ...], 1 <= M <= 64.
    """
    x = lp_stack.contiguous()
    m = x.shape[0]
    elts = x[0].numel()
    need(1 <= m <= 64 and 1 <= elts <= 131072, f"mix_logprobs bounds M={m} elts={elts}")
    out = torch.empty(x.shape[1:], dtype=torch.float32, device=x.device)
    launch("db_gpu_mix_logprobs", elts, [ptr(x), ptr(out), u(m), u(elts), f(math.log(m))])
    COUNT["mix_logprob_elements"] += elts * m
    return out
