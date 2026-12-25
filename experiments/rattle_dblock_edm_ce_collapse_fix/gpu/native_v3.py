"""Rattle-emitted Turing sm_75 FP32 PTX v3 CUDA Driver Wrapper.

Loads the 5 new Rattle-emitted sm_75 kernels in db_kernels_v3.ptx alongside
native_v2 (db_kernels_v2.ptx) so every discrete-CE collapse-fix weighting,
cosine-normalized spherical head logit evaluation, and EDM target-MSE check
executes directly on real Turing FP32 GPU hardware:
  1. db_gpu_inv_edm_weight           : w_inv(sigma) = s^2 / (s^2 + sd^2) in [0, 1)
  2. db_gpu_leakage_gated_snr_weight : 0 if c_skip(s) > max_cskip else w_inv(s)
  3. db_gpu_min_snr_weight           : min(1.0, gamma * s^2 / sd^2) in [0, 1]
  4. db_gpu_cosine_head_logits       : g * clamp(<x, w> / (||x||_eps * ||w||_eps), -1, 1)
  5. db_gpu_edm_mse_row_loss         : ((s^2 + sd^2)/(s^2 * sd^2)) * mean_k (d_k - c_k)^2
"""
import ctypes as C
import math
import pathlib
import torch

LIB = None
MODULE_V3 = None
FUN_V3 = {}
COUNT_V3 = {
    "inv_edm_weight_calls": 0,
    "inv_edm_weight_elems": 0,
    "leakage_gated_calls": 0,
    "leakage_gated_elems": 0,
    "min_snr_calls": 0,
    "min_snr_elems": 0,
    "cosine_head_calls": 0,
    "cosine_head_logits": 0,
    "edm_mse_loss_calls": 0,
    "edm_mse_loss_rows": 0,
}

KERNELS_V3 = (
    "db_gpu_inv_edm_weight",
    "db_gpu_leakage_gated_snr_weight",
    "db_gpu_min_snr_weight",
    "db_gpu_cosine_head_logits",
    "db_gpu_edm_mse_row_loss",
)


def reset_v3():
    for k in COUNT_V3:
        COUNT_V3[k] = 0


def _check(rc):
    if rc != 0:
        raise RuntimeError(f"CUDA driver error rc={rc}")


def load_v3(ptx_path):
    global LIB, MODULE_V3
    torch.cuda.init()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    torch.cuda.set_device(0)
    _ = torch.empty(1, device="cuda")
    torch.cuda.synchronize()
    LIB = C.CDLL("libcuda.so.1")
    u = C.c_uint
    p = C.c_void_p
    LIB.cuInit.argtypes = [u]
    LIB.cuModuleLoadData.argtypes = [C.POINTER(p), p]
    LIB.cuModuleGetFunction.argtypes = [C.POINTER(p), p, C.c_char_p]
    LIB.cuLaunchKernel.argtypes = [p, u, u, u, u, u, u, u, p, C.POINTER(p), C.POINTER(p)]
    for fn_name in ("cuInit", "cuModuleLoadData", "cuModuleGetFunction", "cuLaunchKernel"):
        getattr(LIB, fn_name).restype = C.c_int
    _check(LIB.cuInit(0))
    data = pathlib.Path(ptx_path).read_bytes() + b"\x00"
    buf = C.create_string_buffer(data)
    mod = p()
    _check(LIB.cuModuleLoadData(C.byref(mod), buf))
    MODULE_V3 = mod
    for k in KERNELS_V3:
        fn = p()
        _check(LIB.cuModuleGetFunction(C.byref(fn), mod, k.encode("ascii")))
        FUN_V3[k] = fn


def _launch(name, n_threads, args, block=128):
    if MODULE_V3 is None:
        raise RuntimeError("Call load_v3(ptx_path) first")
    grid = (int(n_threads) + block - 1) // block
    if grid <= 0:
        return
    ptrs = (C.c_void_p * len(args))(*[C.cast(C.byref(a), C.c_void_p) for a in args])
    stream = C.c_void_p(torch.cuda.current_stream().cuda_stream)
    _check(LIB.cuLaunchKernel(FUN_V3[name], grid, 1, 1, block, 1, 1, 0, stream, ptrs, None))


def inv_edm_weight(sigma, sigma_data_sq=0.25):
    s = sigma.contiguous().float()
    n = int(s.numel())
    out = torch.empty_like(s)
    _launch(
        "db_gpu_inv_edm_weight",
        n,
        [C.c_uint64(s.data_ptr()), C.c_uint64(out.data_ptr()), C.c_uint32(n), C.c_float(float(sigma_data_sq))],
    )
    COUNT_V3["inv_edm_weight_calls"] += 1
    COUNT_V3["inv_edm_weight_elems"] += n
    return out


def leakage_gated_snr_weight(sigma, sigma_data_sq=0.25, max_cskip=0.25):
    s = sigma.contiguous().float()
    n = int(s.numel())
    out = torch.empty_like(s)
    _launch(
        "db_gpu_leakage_gated_snr_weight",
        n,
        [
            C.c_uint64(s.data_ptr()),
            C.c_uint64(out.data_ptr()),
            C.c_uint32(n),
            C.c_float(float(sigma_data_sq)),
            C.c_float(float(max_cskip)),
        ],
    )
    COUNT_V3["leakage_gated_calls"] += 1
    COUNT_V3["leakage_gated_elems"] += n
    return out


def min_snr_weight(sigma, sigma_data_sq=0.25, gamma=5.0):
    s = sigma.contiguous().float()
    n = int(s.numel())
    out = torch.empty_like(s)
    _launch(
        "db_gpu_min_snr_weight",
        n,
        [
            C.c_uint64(s.data_ptr()),
            C.c_uint64(out.data_ptr()),
            C.c_uint32(n),
            C.c_float(float(sigma_data_sq)),
            C.c_float(float(gamma)),
        ],
    )
    COUNT_V3["min_snr_calls"] += 1
    COUNT_V3["min_snr_elems"] += n
    return out


def cosine_head_logits(x, weight, scale, eps=1e-6):
    """x: [..., W], weight: [V, W] -> logits: [..., V] computed by Rattle sm_75 PTX kernel."""
    orig_shape = x.shape[:-1]
    w_dim = int(x.shape[-1])
    v_dim = int(weight.shape[0])
    x2 = x.reshape(-1, w_dim).contiguous().float()
    w2 = weight.contiguous().float()
    nr = int(x2.shape[0])
    out = torch.empty((nr, v_dim), device=x.device, dtype=torch.float32)
    _launch(
        "db_gpu_cosine_head_logits",
        nr * v_dim,
        [
            C.c_uint64(x2.data_ptr()),
            C.c_uint64(w2.data_ptr()),
            C.c_uint64(out.data_ptr()),
            C.c_uint32(nr),
            C.c_uint32(w_dim),
            C.c_uint32(v_dim),
            C.c_float(float(scale)),
            C.c_float(float(eps)),
        ],
    )
    COUNT_V3["cosine_head_calls"] += 1
    COUNT_V3["cosine_head_logits"] += nr * v_dim
    return out.reshape(*orig_shape, v_dim)


def edm_mse_row_loss(d, clean, sigma, sigma_data_sq=0.25):
    """d, clean: [B, T, W], sigma: [B] -> row losses: [B, T] computed by Rattle sm_75 PTX."""
    B, T, W = d.shape
    d2 = d.reshape(B * T, W).contiguous().float()
    c2 = clean.reshape(B * T, W).contiguous().float()
    s2 = sigma.contiguous().float()
    out = torch.empty((B * T,), device=d.device, dtype=torch.float32)
    _launch(
        "db_gpu_edm_mse_row_loss",
        B * T,
        [
            C.c_uint64(d2.data_ptr()),
            C.c_uint64(c2.data_ptr()),
            C.c_uint64(s2.data_ptr()),
            C.c_uint64(out.data_ptr()),
            C.c_uint32(B * T),
            C.c_uint32(W),
            C.c_uint32(T),
            C.c_float(float(sigma_data_sq)),
        ],
    )
    COUNT_V3["edm_mse_loss_calls"] += 1
    COUNT_V3["edm_mse_loss_rows"] += B * T
    return out.reshape(B, T)


def qualify_v3(ptx_path):
    """Hardware parity, scale-invariance, and worst-case M=1 NLL bound qualification on sm_75."""
    load_v3(ptx_path)
    g = torch.Generator().manual_seed(20261225)
    sig = torch.tensor([0.002, 0.01, 0.1, 0.25, 0.5, 0.86, 0.87, 1.0, 4.0, 20.0, 80.0], dtype=torch.float32, device="cuda")

    # 1. inv_edm_weight parity
    w_inv_gpu = inv_edm_weight(sig, 0.25)
    sig64 = sig.double().cpu()
    w_inv_ref = (sig64 * sig64) / (sig64 * sig64 + 0.25)
    err_inv = float((w_inv_gpu.double().cpu() - w_inv_ref).abs().max().item())

    # 2. leakage_gated_snr_weight parity (max_cskip=0.25 -> gate at sigma^2 >= 0.75, i.e. sigma >= 0.8660254)
    w_gate_gpu = leakage_gated_snr_weight(sig, 0.25, 0.25)
    cskip64 = 0.25 / (sig64 * sig64 + 0.25)
    w_gate_ref = torch.where(cskip64 > 0.25, torch.zeros_like(w_inv_ref), w_inv_ref)
    err_gate = float((w_gate_gpu.double().cpu() - w_gate_ref).abs().max().item())
    # Verify sigma=0.002..0.86 are strictly zeroed and 0.87..80.0 are strictly positive
    leaking_zeroed = bool((w_gate_gpu[:6] == 0.0).all().item() and (w_gate_gpu[6:] > 0.74).all().item())

    # 3. min_snr_weight parity
    w_msnr_gpu = min_snr_weight(sig, 0.25, 5.0)
    w_msnr_ref = torch.clamp(5.0 * sig64 * sig64 / 0.25, 0.0, 1.0)
    err_msnr = float((w_msnr_gpu.double().cpu() - w_msnr_ref).abs().max().item())

    # 4. cosine_head_logits parity + scale invariance (w vs 1000*w) + |logit| <= g_max + M=1 NLL bound
    x = torch.randn((64, 32), generator=g, dtype=torch.float32).cuda()
    w = torch.randn((256, 32), generator=g, dtype=torch.float32).cuda()
    scale = 4.0
    eps = 1e-6
    lg_gpu = cosine_head_logits(x, w, scale=scale, eps=eps)
    lg_scaled_gpu = cosine_head_logits(x, w * 1000.0, scale=scale, eps=eps)
    x64, w64 = x.double().cpu(), w.double().cpu()
    dot64 = x64 @ w64.T
    nx64 = torch.sqrt((x64 * x64).sum(dim=-1, keepdim=True) + eps)
    nw64 = torch.sqrt((w64 * w64).sum(dim=-1, keepdim=True) + eps)
    lg_ref = scale * torch.clamp(dot64 / (nx64 @ nw64.T), -1.0, 1.0)
    err_cos = float((lg_gpu.double().cpu() - lg_ref).abs().max().item())
    err_scale_inv = float((lg_gpu - lg_scaled_gpu).abs().max().item())
    max_abs_logit = float(lg_gpu.abs().max().item())
    all_finite_cos = bool(torch.isfinite(lg_gpu).all().item())
    # Worst-case M=1 NLL across all 64*256 token targets:
    logp = torch.log_softmax(lg_gpu, dim=-1)
    worst_nll = float((-logp).max().item())
    proved_nll_ceil = math.log(256.0) + 2.0 * scale

    # 5. edm_mse_row_loss parity
    d = torch.randn((2, 32, 32), generator=g, dtype=torch.float32).cuda()
    clean = torch.randn((2, 32, 32), generator=g, dtype=torch.float32).cuda()
    s_b = torch.tensor([0.5, 4.0], dtype=torch.float32, device="cuda")
    mse_gpu = edm_mse_row_loss(d, clean, s_b, 0.25)
    s64 = s_b.double().cpu()[:, None]
    w_edm64 = (s64 * s64 + 0.25) / (s64 * s64 * 0.25)
    mse_ref = w_edm64 * ((d.double().cpu() - clean.double().cpu()) ** 2).mean(dim=-1)
    err_mse = float((mse_gpu.double().cpu() - mse_ref).abs().max().item())

    torch.cuda.synchronize()
    report = {
        "device": torch.cuda.get_device_name(0),
        "err_inv_edm_weight": err_inv,
        "err_leakage_gated_weight": err_gate,
        "leaking_states_strictly_zeroed": leaking_zeroed,
        "err_min_snr_weight": err_msnr,
        "err_cosine_head_logits": err_cos,
        "err_cosine_scale_invariance_1000x": err_scale_inv,
        "cosine_max_abs_logit": max_abs_logit,
        "cosine_scale_cap": scale,
        "cosine_all_finite": all_finite_cos,
        "cosine_worst_m1_nll_nats": worst_nll,
        "proved_m1_nll_ceiling_nats": proved_nll_ceil,
        "m1_ceiling_holds": worst_nll <= proved_nll_ceil + 1e-5,
        "err_edm_mse_row_loss": err_mse,
        "all_pass": (
            err_inv < 1e-6
            and err_gate < 1e-6
            and leaking_zeroed
            and err_msnr < 1e-6
            and err_cos < 2e-6
            and err_scale_inv < 1e-5
            and max_abs_logit <= scale + 1e-6
            and all_finite_cos
            and worst_nll <= proved_nll_ceil + 1e-5
            and err_mse < 5e-5
        ),
    }
    return report
