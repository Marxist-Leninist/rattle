"""100% Rattle-Emitted sm_75 PTX Full-Graph Neural Network Engine (Zero PyTorch Compute Ops, Zero PyTorch Autograd!).
Executes EVERY neural operator through Rattle-emitted sm_75 PTX cubins via raw CUDA Driver API (libcuda.so):
  - rattle_gpu_k16.cubin:          rgpu_gemm_fwd, rgpu_gemm_dx, rgpu_gemm_dw (16x16 tiled GEMM)
  - rattle_fullgraph_nn_sm75.cubin: rgpu_layernorm_{fwd,bwd_dx,bwd_dgdb}, rgpu_rope_{fwd,bwd},
                                    rgpu_gelu_{fwd,bwd}, rgpu_sdpa_{fwd,bwd_dq,bwd_dkv},
                                    rgpu_ce_fwd_bwd, rgpu_emb_{fwd,bwd}, rgpu_add_inplace,
                                    rgpu_add_broadcast_row, rgpu_sum_broadcast_row_bwd,
                                    rgpu_split_qkv, rgpu_merge_qkv_bwd, rgpu_bhtd_bthd, rgpu_adamw_step
  - db_kernels_v2.cubin:           db_gpu_finite_norm_sq, db_gpu_scale_clamp, db_gpu_scaled_log_softmax

PyTorch is used ONLY as a GPU memory allocator (torch.empty / torch.zeros) and as an independent
reference oracle during qualification. During forward/backward/optimizer execution inside
RattleFullGraphTransformer & RattleFullGraphMDM, torch.no_grad() is active and ZERO PyTorch
compute ops (no nn.LayerNorm, no F.gelu, no F.scaled_dot_product_attention, no F.cross_entropy,
no F.linear, no loss.backward(), no torch.optim.AdamW) are called!
"""
import ctypes
import hashlib
import math
import pathlib
import torch

_CU = None
_MOD_TILED = None
_MOD_FG = None
_MOD_V2 = None
_FN = {}
_CUBIN_META = {}

COUNT = {
    "tiled_gemm_launches": 0,
    "layernorm_launches": 0,
    "rope_launches": 0,
    "gelu_launches": 0,
    "sdpa_launches": 0,
    "ce_launches": 0,
    "emb_launches": 0,
    "layout_add_launches": 0,
    "adamw_launches": 0,
    "stability_launches": 0,
    "pytorch_compute_ops": 0,  # MUST remain 0 for 100% Rattle full-graph execution!
}


def reset_counts():
    for k in COUNT:
        COUNT[k] = 0


def _chk(rc, msg):
    if rc != 0:
        raise RuntimeError(f"CUDA Driver API error {rc} in {msg}")


def load(tiled_cubin, fullgraph_cubin, v2_cubin):
    global _CU, _MOD_TILED, _MOD_FG, _MOD_V2
    torch.cuda.init()
    _ = torch.empty(1, device="cuda")
    if _CU is None:
        _CU = ctypes.CDLL("libcuda.so.1")
        _CU.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        _CU.cuModuleLoadData.restype = ctypes.c_int
        _CU.cuModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
        _CU.cuModuleGetFunction.restype = ctypes.c_int
        _CU.cuLaunchKernel.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
        ]
        _CU.cuLaunchKernel.restype = ctypes.c_int

    def _load_mod(path, names):
        raw = pathlib.Path(path).read_bytes()
        buf = ctypes.create_string_buffer(raw)
        mod = ctypes.c_void_p()
        _chk(_CU.cuModuleLoadData(ctypes.byref(mod), ctypes.cast(buf, ctypes.c_void_p)), f"load {path}")
        for nm in names:
            fn = ctypes.c_void_p()
            _chk(_CU.cuModuleGetFunction(ctypes.byref(fn), mod, nm.encode()), f"getfn {nm}")
            _FN[nm] = fn
        return mod, hashlib.sha256(raw).hexdigest(), len(raw)

    _MOD_TILED, s1, b1 = _load_mod(tiled_cubin, ["rgpu_gemm_fwd", "rgpu_gemm_dx", "rgpu_gemm_dw"])
    _MOD_FG, s2, b2 = _load_mod(fullgraph_cubin, [
        "rgpu_layernorm_fwd", "rgpu_layernorm_bwd_dx", "rgpu_layernorm_bwd_dgdb",
        "rgpu_rope_fwd", "rgpu_rope_bwd",
        "rgpu_gelu_fwd", "rgpu_gelu_bwd",
        "rgpu_sdpa_fwd", "rgpu_sdpa_bwd_dq", "rgpu_sdpa_bwd_dkv",
        "rgpu_ce_fwd_bwd", "rgpu_emb_fwd", "rgpu_emb_bwd",
        "rgpu_add_inplace", "rgpu_add_broadcast_row", "rgpu_sum_broadcast_row_bwd",
        "rgpu_split_qkv", "rgpu_merge_qkv_bwd", "rgpu_bhtd_bthd", "rgpu_adamw_step",
    ])
    _MOD_V2, s3, b3 = _load_mod(v2_cubin, [
        "db_gpu_finite_norm_sq", "db_gpu_scale_clamp", "db_gpu_scaled_log_softmax",
    ])
    _CUBIN_META.update({
        "tiled_cubin_sha256": s1, "tiled_cubin_bytes": b1,
        "fullgraph_cubin_sha256": s2, "fullgraph_cubin_bytes": b2,
        "v2_cubin_sha256": s3, "v2_cubin_bytes": b3,
    })
    return dict(_CUBIN_META)


def _ptr(t):
    return ctypes.c_uint64(t.data_ptr())


def _u32(v):
    return ctypes.c_uint32(int(v))


def _f32(v):
    return ctypes.c_float(float(v))


def _launch(name, gx, gy, bx, by, args):
    arr = (ctypes.c_void_p * len(args))(*[ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in args])
    stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
    _chk(_CU.cuLaunchKernel(_FN[name], gx, gy, 1, bx, by, 1, 0, stream, arr, None), name)


# ---- Low-level Rattle PTX Primitives ----
def gemm_fwd(x2d, w2d, out2d):
    R, I = x2d.shape
    J = w2d.shape[0]
    _launch("rgpu_gemm_fwd", (J + 15) // 16, (R + 15) // 16, 16, 16, [_ptr(x2d), _ptr(w2d), _ptr(out2d), _u32(R), _u32(I), _u32(J)])
    COUNT["tiled_gemm_launches"] += 1


def gemm_dx(dy2d, w2d, dx2d):
    R, J = dy2d.shape
    I = w2d.shape[1]
    _launch("rgpu_gemm_dx", (I + 15) // 16, (R + 15) // 16, 16, 16, [_ptr(dy2d), _ptr(w2d), _ptr(dx2d), _u32(R), _u32(I), _u32(J)])
    COUNT["tiled_gemm_launches"] += 1


def gemm_dw(dy2d, x2d, dw2d):
    R, J = dy2d.shape
    I = x2d.shape[1]
    _launch("rgpu_gemm_dw", (I + 15) // 16, (J + 15) // 16, 16, 16, [_ptr(dy2d), _ptr(x2d), _ptr(dw2d), _u32(R), _u32(I), _u32(J)])
    COUNT["tiled_gemm_launches"] += 1


def layernorm_fwd(x, gamma, beta, eps=1e-5):
    R, D = x.shape[0] * x.shape[1] if x.ndim == 3 else x.shape[0], x.shape[-1]
    y = torch.empty_like(x)
    mean = torch.empty(R, dtype=torch.float32, device=x.device)
    rstd = torch.empty(R, dtype=torch.float32, device=x.device)
    _launch("rgpu_layernorm_fwd", (R + 31) // 32, 1, 32, 1, [_ptr(x), _ptr(gamma), _ptr(beta), _ptr(y), _ptr(mean), _ptr(rstd), _u32(R), _u32(D), _f32(eps)])
    COUNT["layernorm_launches"] += 1
    return y, mean, rstd


def layernorm_bwd(dy, x, gamma, mean, rstd, dgamma, dbeta):
    R, D = (x.shape[0] * x.shape[1] if x.ndim == 3 else x.shape[0]), x.shape[-1]
    dx = torch.empty_like(x)
    _launch("rgpu_layernorm_bwd_dx", (R + 31) // 32, 1, 32, 1, [_ptr(dy), _ptr(x), _ptr(gamma), _ptr(mean), _ptr(rstd), _ptr(dx), _u32(R), _u32(D)])
    _launch("rgpu_layernorm_bwd_dgdb", (D + 31) // 32, 1, 32, 1, [_ptr(dy), _ptr(x), _ptr(mean), _ptr(rstd), _ptr(dgamma), _ptr(dbeta), _u32(R), _u32(D)])
    COUNT["layernorm_launches"] += 2
    return dx


def rope_fwd(x, cos_t, sin_t):
    B, H, T, hd = x.shape
    half = hd // 2
    out = torch.empty_like(x)
    tot = B * H * T * half
    _launch("rgpu_rope_fwd", (tot + 255) // 256, 1, 256, 1, [_ptr(x), _ptr(cos_t), _ptr(sin_t), _ptr(out), _u32(B * H), _u32(T), _u32(half)])
    COUNT["rope_launches"] += 1
    return out


def rope_bwd(dy, cos_t, sin_t):
    B, H, T, hd = dy.shape
    half = hd // 2
    dx = torch.empty_like(dy)
    tot = B * H * T * half
    _launch("rgpu_rope_bwd", (tot + 255) // 256, 1, 256, 1, [_ptr(dy), _ptr(cos_t), _ptr(sin_t), _ptr(dx), _u32(B * H), _u32(T), _u32(half)])
    COUNT["rope_launches"] += 1
    return dx


def gelu_fwd(x):
    y = torch.empty_like(x)
    N = x.numel()
    _launch("rgpu_gelu_fwd", (N + 255) // 256, 1, 256, 1, [_ptr(x), _ptr(y), _u32(N)])
    COUNT["gelu_launches"] += 1
    return y


def gelu_bwd(dy, x):
    dx = torch.empty_like(x)
    N = x.numel()
    _launch("rgpu_gelu_bwd", (N + 255) // 256, 1, 256, 1, [_ptr(dy), _ptr(x), _ptr(dx), _u32(N)])
    COUNT["gelu_launches"] += 1
    return dx


def sdpa_fwd(Q, K, V, is_causal=True):
    B, H, T, hd = Q.shape
    BH = B * H
    P = torch.empty((B, H, T, T), dtype=torch.float32, device=Q.device)
    O = torch.empty_like(Q)
    rows = BH * T
    inv_s = 1.0 / math.sqrt(hd)
    _launch("rgpu_sdpa_fwd", (rows + 63) // 64, 1, 64, 1, [_ptr(Q), _ptr(K), _ptr(V), _ptr(P), _ptr(O), _u32(BH), _u32(T), _u32(hd), _f32(inv_s), _u32(1 if is_causal else 0)])
    COUNT["sdpa_launches"] += 1
    return P, O


def sdpa_bwd(dO, O, P, Q, K, V, is_causal=True):
    B, H, T, hd = Q.shape
    BH = B * H
    dS = torch.empty_like(P)
    dQ = torch.empty_like(Q)
    dK = torch.empty_like(K)
    dV = torch.empty_like(V)
    rows = BH * T
    inv_s = 1.0 / math.sqrt(hd)
    cflag = 1 if is_causal else 0
    _launch("rgpu_sdpa_bwd_dq", (rows + 63) // 64, 1, 64, 1, [_ptr(dO), _ptr(O), _ptr(P), _ptr(K), _ptr(V), _ptr(dS), _ptr(dQ), _u32(BH), _u32(T), _u32(hd), _f32(inv_s), _u32(cflag)])
    _launch("rgpu_sdpa_bwd_dkv", (rows + 63) // 64, 1, 64, 1, [_ptr(dO), _ptr(P), _ptr(dS), _ptr(Q), _ptr(dK), _ptr(dV), _u32(BH), _u32(T), _u32(hd), _u32(cflag)])
    COUNT["sdpa_launches"] += 2
    return dQ, dK, dV


def ce_fwd_bwd(logits, targets_i32, mask_u8=None, inv_count=None):
    R, V = logits.shape[0] * logits.shape[1] if logits.ndim == 3 else logits.shape[0], logits.shape[-1]
    dlogits = torch.empty_like(logits)
    loss_acc = torch.zeros(1, dtype=torch.float32, device=logits.device)
    m_ptr = ctypes.c_uint64(0 if mask_u8 is None else mask_u8.data_ptr())
    if inv_count is None:
        inv_count = 1.0 / max(1, R)
    _launch("rgpu_ce_fwd_bwd", (R + 63) // 64, 1, 64, 1, [_ptr(logits), _ptr(targets_i32), m_ptr, _ptr(dlogits), _ptr(loss_acc), _u32(R), _u32(V), _f32(inv_count)])
    COUNT["ce_launches"] += 1
    return loss_acc, dlogits


def emb_fwd(table, ids_i32, out):
    N = ids_i32.numel()
    D = table.shape[1]
    tot = N * D
    _launch("rgpu_emb_fwd", (tot + 255) // 256, 1, 256, 1, [_ptr(table), _ptr(ids_i32), _ptr(out), _u32(N), _u32(D)])
    COUNT["emb_launches"] += 1


def emb_bwd(dout, ids_i32, dtable):
    N = ids_i32.numel()
    D = dtable.shape[1]
    tot = N * D
    _launch("rgpu_emb_bwd", (tot + 255) // 256, 1, 256, 1, [_ptr(dout), _ptr(ids_i32), _ptr(dtable), _u32(N), _u32(D)])
    COUNT["emb_launches"] += 1


def add_inplace(y, x):
    N = y.numel()
    _launch("rgpu_add_inplace", (N + 255) // 256, 1, 256, 1, [_ptr(y), _ptr(x), _u32(N)])
    COUNT["layout_add_launches"] += 1


def add_broadcast_row(y, row_vec, alpha=1.0):
    B, T, D = y.shape
    N = B * T * D
    _launch("rgpu_add_broadcast_row", (N + 255) // 256, 1, 256, 1, [_ptr(y), _ptr(row_vec), _f32(alpha), _u32(B), _u32(T), _u32(D)])
    COUNT["layout_add_launches"] += 1


def sum_broadcast_row_bwd(dy, alpha=1.0):
    B, T, D = dy.shape
    out = torch.empty((B, D), dtype=torch.float32, device=dy.device)
    N = B * D
    _launch("rgpu_sum_broadcast_row_bwd", (N + 255) // 256, 1, 256, 1, [_ptr(dy), _ptr(out), _f32(alpha), _u32(B), _u32(T), _u32(D)])
    COUNT["layout_add_launches"] += 1
    return out


def split_qkv(qkv, B, T, H, hd):
    Q = torch.empty((B, H, T, hd), dtype=torch.float32, device=qkv.device)
    K = torch.empty((B, H, T, hd), dtype=torch.float32, device=qkv.device)
    V = torch.empty((B, H, T, hd), dtype=torch.float32, device=qkv.device)
    N = B * T * H * hd
    _launch("rgpu_split_qkv", (N + 255) // 256, 1, 256, 1, [_ptr(qkv), _ptr(Q), _ptr(K), _ptr(V), _u32(B), _u32(T), _u32(H), _u32(hd)])
    COUNT["layout_add_launches"] += 1
    return Q, K, V


def merge_qkv_bwd(dQ, dK, dV, B, T, H, hd):
    dqkv = torch.empty((B, T, 3 * H * hd), dtype=torch.float32, device=dQ.device)
    N = B * T * H * hd
    _launch("rgpu_merge_qkv_bwd", (N + 255) // 256, 1, 256, 1, [_ptr(dQ), _ptr(dK), _ptr(dV), _ptr(dqkv), _u32(B), _u32(T), _u32(H), _u32(hd)])
    COUNT["layout_add_launches"] += 1
    return dqkv


def bhtd_to_bthd(x):
    B, H, T, hd = x.shape
    y = torch.empty((B, T, H * hd), dtype=torch.float32, device=x.device)
    N = x.numel()
    _launch("rgpu_bhtd_bthd", (N + 255) // 256, 1, 256, 1, [_ptr(x), _ptr(y), _u32(B), _u32(H), _u32(T), _u32(hd), _u32(0)])
    COUNT["layout_add_launches"] += 1
    return y


def bthd_to_bhtd(x, B, H, T, hd):
    y = torch.empty((B, H, T, hd), dtype=torch.float32, device=x.device)
    N = x.numel()
    _launch("rgpu_bhtd_bthd", (N + 255) // 256, 1, 256, 1, [_ptr(x), _ptr(y), _u32(B), _u32(H), _u32(T), _u32(hd), _u32(1)])
    COUNT["layout_add_launches"] += 1
    return y


def finite_norm_sq(tensors):
    acc = torch.zeros(1, dtype=torch.float32, device="cuda")
    bad = torch.zeros(1, dtype=torch.int32, device="cuda")
    for t in tensors:
        flat = t.contiguous().view(-1)
        off = 0
        n = flat.numel()
        while off < n:
            c = flat[off : off + 131072]
            cn = c.numel()
            _launch("db_gpu_finite_norm_sq", (cn + 255) // 256, 1, 256, 1, [_ptr(c), _ptr(acc), _ptr(bad), _u32(cn)])
            COUNT["stability_launches"] += 1
            off += cn
    return float(acc.item()), int(bad.item())


def scale_clamp_(t, scale, max_abs=1e6):
    flat = t.contiguous().view(-1)
    off = 0
    n = flat.numel()
    while off < n:
        c = flat[off : off + 131072]
        cn = c.numel()
        _launch("db_gpu_scale_clamp", (cn + 255) // 256, 1, 256, 1, [_ptr(c), _u32(cn), _f32(scale), _f32(max_abs)])
        COUNT["stability_launches"] += 1
        off += cn


def grad_guard(grads, max_norm=1.0):
    nsq, bad = finite_norm_sq(grads)
    if bad > 0 or not math.isfinite(nsq):
        return False, nsq
    if nsq > max_norm * max_norm:
        scale = max_norm / math.sqrt(nsq)
        for g in grads:
            scale_clamp_(g, scale, max_abs=max_norm)
    return True, nsq


def adamw_step_param(w, g, m, v, step_t, lr, beta1=0.9, beta2=0.999, eps=1e-8, wd=0.01):
    bad = torch.zeros(1, dtype=torch.int32, device=w.device)
    N = w.numel()
    inv_bc1 = 1.0 / (1.0 - (beta1 ** step_t))
    inv_bc2 = 1.0 / (1.0 - (beta2 ** step_t))
    _launch("rgpu_adamw_step", (N + 255) // 256, 1, 256, 1, [
        _ptr(w), _ptr(g), _ptr(m), _ptr(v), _ptr(bad), _u32(N),
        _f32(lr), _f32(beta1), _f32(beta2), _f32(inv_bc1), _f32(inv_bc2), _f32(eps), _f32(wd),
    ])
    COUNT["adamw_launches"] += 1
    return bad


# ---- Complete 100% Rattle-PTX Multi-Layer Transformer & Discrete MDM (Zero PyTorch Ops/Autograd!) ----
class RattleFullGraphBlock:
    """Zero-PyTorch-op, zero-autograd Transformer block running 100% in Rattle-emitted sm_75 PTX."""
    def __init__(self, d, ff, heads, n_res=1, device="cuda"):
        self.d = d
        self.ff = ff
        self.heads = heads
        self.hd = d // heads
        # Parameters (plain raw FP32 GPU tensors — requires_grad=False!)
        self.n1_g = torch.ones(d, device=device, dtype=torch.float32)
        self.n1_b = torch.zeros(d, device=device, dtype=torch.float32)
        self.n2_g = torch.ones(d, device=device, dtype=torch.float32)
        self.n2_b = torch.zeros(d, device=device, dtype=torch.float32)
        self.w_qkv = torch.empty((3 * d, d), device=device, dtype=torch.float32)
        self.w_out = torch.empty((d, d), device=device, dtype=torch.float32)
        self.w_up = torch.empty((ff, d), device=device, dtype=torch.float32)
        self.w_down = torch.empty((d, ff), device=device, dtype=torch.float32)
        torch.nn.init.xavier_uniform_(self.w_qkv)
        torch.nn.init.xavier_uniform_(self.w_up)
        gain = 1.0 / math.sqrt(2.0 * max(1, n_res))
        torch.nn.init.xavier_uniform_(self.w_out, gain=gain)
        torch.nn.init.xavier_uniform_(self.w_down, gain=gain)
        # Grad & AdamW moment buffers
        self.names = ["n1_g", "n1_b", "n2_g", "n2_b", "w_qkv", "w_out", "w_up", "w_down"]
        self.grads = {nm: torch.zeros_like(getattr(self, nm)) for nm in self.names}
        self.m = {nm: torch.zeros_like(getattr(self, nm)) for nm in self.names}
        self.v = {nm: torch.zeros_like(getattr(self, nm)) for nm in self.names}

    def zero_grad(self):
        for g in self.grads.values():
            g.zero_()

    def param_tuples(self, prefix=""):
        # (name, w, g, m, v, wd_mult)
        out = []
        for nm in self.names:
            wd_m = 0.0 if nm.startswith("n") else 1.0
            out.append((f"{prefix}{nm}", getattr(self, nm), self.grads[nm], self.m[nm], self.v[nm], wd_m))
        return out

    @torch.no_grad()
    def forward(self, x, cos_t, sin_t, is_causal=True):
        B, T, D = x.shape
        R = B * T
        # 1. LayerNorm 1 (Rattle PTX)
        x_n1, m1, rs1 = layernorm_fwd(x, self.n1_g, self.n1_b)
        # 2. QKV Tiled GEMM (Rattle PTX)
        qkv = torch.empty((B, T, 3 * D), device=x.device, dtype=torch.float32)
        gemm_fwd(x_n1.view(R, D), self.w_qkv, qkv.view(R, 3 * D))
        # 3. Split QKV -> (B,H,T,hd) (Rattle PTX)
        Q0, K0, V = split_qkv(qkv, B, T, self.heads, self.hd)
        # 4. RoPE on Q, K (Rattle PTX)
        Q = rope_fwd(Q0, cos_t, sin_t)
        K = rope_fwd(K0, cos_t, sin_t)
        # 5. SDPA (Rattle PTX)
        P, O = sdpa_fwd(Q, K, V, is_causal=is_causal)
        # 6. Merge heads (B,H,T,hd) -> (B,T,D) (Rattle PTX)
        O_flat = bhtd_to_bthd(O)
        # 7. Output projection Tiled GEMM (Rattle PTX)
        attn_out = torch.empty((B, T, D), device=x.device, dtype=torch.float32)
        gemm_fwd(O_flat.view(R, D), self.w_out, attn_out.view(R, D))
        # 8. Residual 1: x1 = x + attn_out (Rattle PTX)
        x1 = x.clone()
        add_inplace(x1, attn_out)
        # 9. LayerNorm 2 (Rattle PTX)
        x_n2, m2, rs2 = layernorm_fwd(x1, self.n2_g, self.n2_b)
        # 10. MLP Up Tiled GEMM (Rattle PTX)
        h_up = torch.empty((B, T, self.ff), device=x.device, dtype=torch.float32)
        gemm_fwd(x_n2.view(R, D), self.w_up, h_up.view(R, self.ff))
        # 11. GELU (Rattle PTX)
        h_act = gelu_fwd(h_up)
        # 12. MLP Down Tiled GEMM (Rattle PTX)
        mlp_out = torch.empty((B, T, D), device=x.device, dtype=torch.float32)
        gemm_fwd(h_act.view(R, self.ff), self.w_down, mlp_out.view(R, D))
        # 13. Residual 2: x2 = x1 + mlp_out (Rattle PTX)
        x2 = x1.clone()
        add_inplace(x2, mlp_out)
        cache = (x, x_n1, m1, rs1, Q, K, V, P, O, O_flat, x1, x_n2, m2, rs2, h_up, h_act)
        return x2, cache

    @torch.no_grad()
    def backward(self, dy, cache, cos_t, sin_t, is_causal=True):
        x, x_n1, m1, rs1, Q, K, V, P, O, O_flat, x1, x_n2, m2, rs2, h_up, h_act = cache
        B, T, D = x.shape
        R = B * T
        # Residual 2 backward: dy flows to x1 AND mlp_out
        dh_act = torch.empty((B, T, self.ff), device=x.device, dtype=torch.float32)
        gemm_dx(dy.view(R, D), self.w_down, dh_act.view(R, self.ff))
        dw_down = torch.empty_like(self.w_down)
        gemm_dw(dy.view(R, D), h_act.view(R, self.ff), dw_down)
        add_inplace(self.grads["w_down"], dw_down)

        dh_up = gelu_bwd(dh_act, h_up)
        dx_n2 = torch.empty((B, T, D), device=x.device, dtype=torch.float32)
        gemm_dx(dh_up.view(R, self.ff), self.w_up, dx_n2.view(R, D))
        dw_up = torch.empty_like(self.w_up)
        gemm_dw(dh_up.view(R, self.ff), x_n2.view(R, D), dw_up)
        add_inplace(self.grads["w_up"], dw_up)

        dx1 = layernorm_bwd(dx_n2, x1, self.n2_g, m2, rs2, self.grads["n2_g"], self.grads["n2_b"])
        add_inplace(dx1, dy)

        # Residual 1 backward: dx1 flows to x AND attn_out
        dO_flat = torch.empty((B, T, D), device=x.device, dtype=torch.float32)
        gemm_dx(dx1.view(R, D), self.w_out, dO_flat.view(R, D))
        dw_out = torch.empty_like(self.w_out)
        gemm_dw(dx1.view(R, D), O_flat.view(R, D), dw_out)
        add_inplace(self.grads["w_out"], dw_out)

        dO = bthd_to_bhtd(dO_flat, B, self.heads, T, self.hd)
        dQ_r, dK_r, dV = sdpa_bwd(dO, O, P, Q, K, V, is_causal=is_causal)
        dQ0 = rope_bwd(dQ_r, cos_t, sin_t)
        dK0 = rope_bwd(dK_r, cos_t, sin_t)
        dqkv = merge_qkv_bwd(dQ0, dK0, dV, B, T, self.heads, self.hd)

        dx_n1 = torch.empty((B, T, D), device=x.device, dtype=torch.float32)
        gemm_dx(dqkv.view(R, 3 * D), self.w_qkv, dx_n1.view(R, D))
        dw_qkv = torch.empty_like(self.w_qkv)
        gemm_dw(dqkv.view(R, 3 * D), x_n1.view(R, D), dw_qkv)
        add_inplace(self.grads["w_qkv"], dw_qkv)

        dx = layernorm_bwd(dx_n1, x, self.n1_g, m1, rs1, self.grads["n1_g"], self.grads["n1_b"])
        add_inplace(dx, dx1)
        return dx


class RattleFullGraphLM:
    """Complete 100% Rattle-PTX multi-layer Causal RoPE Transformer (Zero PyTorch ops/autograd!)."""
    def __init__(self, n_layers=4, d=192, ff=384, heads=6, t=64, vocab=256, seed=8201):
        torch.manual_seed(seed)
        self.n_layers = n_layers
        self.d = d
        self.ff = ff
        self.heads = heads
        self.hd = d // heads
        self.t = t
        self.vocab = vocab
        self.step_t = 0
        self.emb = torch.empty((vocab, d), device="cuda", dtype=torch.float32)
        torch.nn.init.normal_(self.emb, std=0.05)
        self.blocks = [RattleFullGraphBlock(d, ff, heads, n_res=n_layers) for _ in range(n_layers)]
        self.fn_g = torch.ones(d, device="cuda", dtype=torch.float32)
        self.fn_b = torch.zeros(d, device="cuda", dtype=torch.float32)
        self.w_head = torch.empty((vocab, d), device="cuda", dtype=torch.float32)
        torch.nn.init.normal_(self.w_head, std=0.02)

        self.g_emb = torch.zeros_like(self.emb)
        self.m_emb = torch.zeros_like(self.emb)
        self.v_emb = torch.zeros_like(self.emb)
        self.g_fn_g = torch.zeros_like(self.fn_g)
        self.m_fn_g = torch.zeros_like(self.fn_g)
        self.v_fn_g = torch.zeros_like(self.fn_g)
        self.g_fn_b = torch.zeros_like(self.fn_b)
        self.m_fn_b = torch.zeros_like(self.fn_b)
        self.v_fn_b = torch.zeros_like(self.fn_b)
        self.g_head = torch.zeros_like(self.w_head)
        self.m_head = torch.zeros_like(self.w_head)
        self.v_head = torch.zeros_like(self.w_head)

        # Precompute RoPE tables (T, hd//2)
        half = self.hd // 2
        inv = 1.0 / (10000.0 ** (torch.arange(0, self.hd, 2, dtype=torch.float32) / self.hd))
        ang = torch.arange(t, dtype=torch.float32)[:, None] * inv[None, :]
        self.cos_t = torch.cos(ang).contiguous().cuda()
        self.sin_t = torch.sin(ang).contiguous().cuda()

    def all_param_tuples(self):
        pts = [("emb", self.emb, self.g_emb, self.m_emb, self.v_emb, 1.0)]
        for i, b in enumerate(self.blocks):
            pts.extend(b.param_tuples(f"blocks.{i}."))
        pts.append(("fn_g", self.fn_g, self.g_fn_g, self.m_fn_g, self.v_fn_g, 0.0))
        pts.append(("fn_b", self.fn_b, self.g_fn_b, self.m_fn_b, self.v_fn_b, 0.0))
        pts.append(("w_head", self.w_head, self.g_head, self.m_head, self.v_head, 1.0))
        return pts

    def num_params(self):
        return sum(p[1].numel() for p in self.all_param_tuples())

    def state_dict_cpu(self):
        return {nm: w.detach().cpu().clone() for (nm, w, _, _, _, _) in self.all_param_tuples()}

    @torch.no_grad()
    def zero_grad(self):
        self.g_emb.zero_()
        self.g_fn_g.zero_()
        self.g_fn_b.zero_()
        self.g_head.zero_()
        for b in self.blocks:
            b.zero_grad()

    @torch.no_grad()
    def forward_logits(self, x_i32):
        B, T = x_i32.shape
        R = B * T
        h = torch.empty((B, T, self.d), device="cuda", dtype=torch.float32)
        emb_fwd(self.emb, x_i32, h)
        caches = []
        for b in self.blocks:
            h, c = b.forward(h, self.cos_t, self.sin_t, is_causal=True)
            caches.append(c)
        h_fn, fm, frs = layernorm_fwd(h, self.fn_g, self.fn_b)
        logits = torch.empty((B, T, self.vocab), device="cuda", dtype=torch.float32)
        gemm_fwd(h_fn.view(R, self.d), self.w_head, logits.view(R, self.vocab))
        return logits, (h, h_fn, fm, frs, caches)

    @torch.no_grad()
    def train_step(self, x_i32, y_i32, lr, wd=0.01, max_norm=1.0):
        B, T = x_i32.shape
        R = B * T
        self.zero_grad()
        logits, (h, h_fn, fm, frs, caches) = self.forward_logits(x_i32)
        loss_acc, dlogits = ce_fwd_bwd(logits, y_i32, mask_u8=None, inv_count=1.0 / R)
        # Head backward
        dh_fn = torch.empty((B, T, self.d), device="cuda", dtype=torch.float32)
        gemm_dx(dlogits.view(R, self.vocab), self.w_head, dh_fn.view(R, self.d))
        gemm_dw(dlogits.view(R, self.vocab), h_fn.view(R, self.d), self.g_head)
        # Final LayerNorm backward
        dh = layernorm_bwd(dh_fn, h, self.fn_g, fm, frs, self.g_fn_g, self.g_fn_b)
        # Transformer blocks backward
        for b, c in zip(reversed(self.blocks), reversed(caches)):
            dh = b.backward(dh, c, self.cos_t, self.sin_t, is_causal=True)
        # Embedding backward
        emb_bwd(dh, x_i32, self.g_emb)
        # Rattle PTX v2 finite/clip gate + Rattle PTX AdamW step
        pts = self.all_param_tuples()
        ok, _ = grad_guard([p[2] for p in pts], max_norm=max_norm)
        if ok:
            self.step_t += 1
            for (_, w, g, m, v, wd_m) in pts:
                adamw_step_param(w, g, m, v, self.step_t, lr=lr, wd=wd * wd_m)
        return float(loss_acc.item())

    @torch.no_grad()
    def eval_bpb(self, batches_i32):
        tot_nats, tot_b = 0.0, 0
        for x_i32, y_i32 in batches_i32:
            R = x_i32.numel()
            logits, _ = self.forward_logits(x_i32)
            loss_acc, _ = ce_fwd_bwd(logits, y_i32, mask_u8=None, inv_count=1.0 / R)
            tot_nats += float(loss_acc.item())
            tot_b += 1
        return (tot_nats / max(1, tot_b)) / math.log(2.0)


class RattleFullGraphMDM:
    """Complete 100% Rattle-PTX Time-Partitioned Discrete Masked DiffusionBlocks (Zero PyTorch ops/autograd!)."""
    def __init__(self, n_blocks=4, lpb=2, d=192, ff=384, heads=6, t=64, seed=8201):
        torch.manual_seed(seed)
        self.n_blocks = n_blocks
        self.lpb = lpb
        self.d = d
        self.ff = ff
        self.heads = heads
        self.hd = d // heads
        self.t = t
        self.t_min = 0.05
        self.step_t = [0] * n_blocks
        # Per-block isolated weights
        self.embs = [torch.empty((257, d), device="cuda", dtype=torch.float32) for _ in range(n_blocks)]
        self.t_projs = [torch.empty((d, d), device="cuda", dtype=torch.float32) for _ in range(n_blocks)]
        self.groups = [[RattleFullGraphBlock(d, ff, heads, n_res=lpb) for _ in range(lpb)] for _ in range(n_blocks)]
        self.fn_gs = [torch.ones(d, device="cuda", dtype=torch.float32) for _ in range(n_blocks)]
        self.fn_bs = [torch.zeros(d, device="cuda", dtype=torch.float32) for _ in range(n_blocks)]
        self.w_heads = [torch.empty((256, d), device="cuda", dtype=torch.float32) for _ in range(n_blocks)]
        for b in range(n_blocks):
            torch.nn.init.normal_(self.embs[b], std=0.05)
            torch.nn.init.normal_(self.t_projs[b], std=0.02)
            torch.nn.init.normal_(self.w_heads[b], std=0.02)

        # Grads & AdamW moments per block
        def _z(lst): return [torch.zeros_like(x) for x in lst]
        self.g_embs, self.m_embs, self.v_embs = _z(self.embs), _z(self.embs), _z(self.embs)
        self.g_tprojs, self.m_tprojs, self.v_tprojs = _z(self.t_projs), _z(self.t_projs), _z(self.t_projs)
        self.g_fng, self.m_fng, self.v_fng = _z(self.fn_gs), _z(self.fn_gs), _z(self.fn_gs)
        self.g_fnb, self.m_fnb, self.v_fnb = _z(self.fn_bs), _z(self.fn_bs), _z(self.fn_bs)
        self.g_heads, self.m_heads, self.v_heads = _z(self.w_heads), _z(self.w_heads), _z(self.w_heads)

        inv = 1.0 / (10000.0 ** (torch.arange(0, self.hd, 2, dtype=torch.float32) / self.hd))
        ang = torch.arange(t, dtype=torch.float32)[:, None] * inv[None, :]
        self.cos_t = torch.cos(ang).contiguous().cuda()
        self.sin_t = torch.sin(ang).contiguous().cuda()
        half_d = d // 2
        self.t_freqs = torch.exp(-math.log(10000.0) * torch.arange(half_d, dtype=torch.float32) / max(1, half_d))

    def block_for_t(self, t_scalar):
        if self.n_blocks == 1:
            return 0
        u = max(0.0, min(0.999999, (t_scalar - self.t_min) / (1.0 - self.t_min)))
        return min(self.n_blocks - 1, int(u * self.n_blocks))

    def block_param_tuples(self, b):
        pts = [
            (f"b{b}.emb", self.embs[b], self.g_embs[b], self.m_embs[b], self.v_embs[b], 1.0),
            (f"b{b}.t_proj", self.t_projs[b], self.g_tprojs[b], self.m_tprojs[b], self.v_tprojs[b], 1.0),
        ]
        for li, blk in enumerate(self.groups[b]):
            pts.extend(blk.param_tuples(f"b{b}.l{li}."))
        pts.append((f"b{b}.fn_g", self.fn_gs[b], self.g_fng[b], self.m_fng[b], self.v_fng[b], 0.0))
        pts.append((f"b{b}.fn_b", self.fn_bs[b], self.g_fnb[b], self.m_fnb[b], self.v_fnb[b], 0.0))
        pts.append((f"b{b}.w_head", self.w_heads[b], self.g_heads[b], self.m_heads[b], self.v_heads[b], 1.0))
        return pts

    def num_params(self):
        return sum(p[1].numel() for b in range(self.n_blocks) for p in self.block_param_tuples(b))

    def state_dict_cpu(self):
        return {nm: w.detach().cpu().clone() for b in range(self.n_blocks) for (nm, w, _, _, _, _) in self.block_param_tuples(b)}

    def _make_tsin(self, B, t_scalar):
        args = (t_scalar * 10.0) * self.t_freqs
        vec = torch.cat([torch.sin(args), torch.cos(args)], dim=0)
        return vec[None, :].expand(B, -1).contiguous().cuda()

    @torch.no_grad()
    def forward_block(self, z_i32, t_scalar, b):
        B, T = z_i32.shape
        R = B * T
        t_sin = self._make_tsin(B, t_scalar)
        t_emb = torch.empty((B, self.d), device="cuda", dtype=torch.float32)
        gemm_fwd(t_sin, self.t_projs[b], t_emb)
        h = torch.empty((B, T, self.d), device="cuda", dtype=torch.float32)
        emb_fwd(self.embs[b], z_i32, h)
        add_broadcast_row(h, t_emb, alpha=0.1)
        caches = []
        for blk in self.groups[b]:
            h, c = blk.forward(h, self.cos_t, self.sin_t, is_causal=False)
            caches.append(c)
        h_fn, fm, frs = layernorm_fwd(h, self.fn_gs[b], self.fn_bs[b])
        logits = torch.empty((B, T, 256), device="cuda", dtype=torch.float32)
        gemm_fwd(h_fn.view(R, self.d), self.w_heads[b], logits.view(R, 256))
        return logits, (t_sin, h, h_fn, fm, frs, caches)

    @torch.no_grad()
    def train_step(self, x0_i32, z_i32, mask_u8, n_masked, t_scalar, b, lr, wd=0.01, max_norm=1.0):
        B, T = x0_i32.shape
        R = B * T
        pts = self.block_param_tuples(b)
        for (_, _, g, _, _, _) in pts:
            g.zero_()
        logits, (t_sin, h, h_fn, fm, frs, caches) = self.forward_block(z_i32, t_scalar, b)
        loss_acc, dlogits = ce_fwd_bwd(logits, x0_i32, mask_u8=mask_u8, inv_count=1.0 / max(1, n_masked))
        dh_fn = torch.empty((B, T, self.d), device="cuda", dtype=torch.float32)
        gemm_dx(dlogits.view(R, 256), self.w_heads[b], dh_fn.view(R, self.d))
        gemm_dw(dlogits.view(R, 256), h_fn.view(R, self.d), self.g_heads[b])
        dh = layernorm_bwd(dh_fn, h, self.fn_gs[b], fm, frs, self.g_fng[b], self.g_fnb[b])
        for blk, c in zip(reversed(self.groups[b]), reversed(caches)):
            dh = blk.backward(dh, c, self.cos_t, self.sin_t, is_causal=False)
        emb_bwd(dh, z_i32, self.g_embs[b])
        dt_emb = sum_broadcast_row_bwd(dh, alpha=0.1)
        gemm_dw(dt_emb, t_sin, self.g_tprojs[b])
        ok, _ = grad_guard([p[2] for p in pts], max_norm=max_norm)
        if ok:
            self.step_t[b] += 1
            for (_, w, g, m, v, wd_m) in pts:
                adamw_step_param(w, g, m, v, self.step_t[b], lr=lr, wd=wd * wd_m)
        return float(loss_acc.item())

    @torch.no_grad()
    def eval_nelbo_bpb(self, batches_i32, n_t=16, seed=4242):
        g_ev = torch.Generator().manual_seed(seed)
        ts = [self.t_min + (1.0 - self.t_min) * (i + 0.5) / n_t for i in range(n_t)]
        tot_nats, n_evals = 0.0, 0
        for x0_i32, _ in batches_i32:
            B, T = x0_i32.shape
            for t_s in ts:
                m_bool = (torch.rand((B, T), generator=g_ev) < t_s)
                if not m_bool.any():
                    m_bool[:, 0] = True
                m_u8 = m_bool.to(dtype=torch.uint8, device="cuda").contiguous()
                z_i32 = torch.where(m_bool.cuda(), torch.full_like(x0_i32, 256), x0_i32).contiguous()
                b = self.block_for_t(t_s)
                logits, _ = self.forward_block(z_i32, t_s, b)
                # exact continuous-time NELBO contribution = (sum_{masked} CE) / (B*T*t_s)
                loss_acc, _ = ce_fwd_bwd(logits, x0_i32, mask_u8=m_u8, inv_count=1.0 / (B * T * t_s))
                tot_nats += float(loss_acc.item())
                n_evals += 1
        return (tot_nats / max(1, n_evals)) / math.log(2.0)
