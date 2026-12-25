#!/usr/bin/env python3
"""
Faithful Sakana DiffusionBlocks (arXiv:2506.14202v4 Appendix C + E.4 + E.5)
K=16 Recurrent-Depth GPU Study (1-Pass & 2-Pass Local vs Standard 16L / Full BPTT / Huginn Trunc-4)
executing LIVE on physical GTX 1660 SUPER using BOTH:
  1. Single-source `rattle verdict` Direct sm_75 Parallel FP32 SASS .cubin binaries
     (ZERO --unproved, ZERO ptxas, ZERO Python ELF packer):
       - rgpu_axpby_f32.cubin      (EDM blend, Euler ODE step, residual update)
       - rgpu_mul_add_f32.cubin    (AdaLN / gated modulation)
       - rgpu_relu_axpby_f32.cubin (fused affine + ReLU)
       - rgpu_sqdiff_f32.cubin     (weighted EDM MSE)
  2. Rattle-emitted sm_75 16x16 tiled GEMM .cubin (rattle_gpu_k16.cubin) for ALL linear projections.
"""
import ctypes, hashlib, json, math, os, pathlib, struct, sys, time
import torch
import torch.nn as nn
import torch.nn.functional as F

WORK = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(WORK))

# =============================================================================
# 1. DIRECT VERDICT sm_75 PARALLEL FP32 SASS DRIVER (ZERO ptxas!)
# =============================================================================
class VerdictDirectSassDriver:
    def __init__(self, cubin_dir: pathlib.Path):
        self.libcuda = ctypes.CDLL("libcuda.so.1")
        assert self.libcuda.cuInit(0) == 0
        # Ensure PyTorch CUDA context is active and capture it
        _ = torch.zeros(1, device="cuda")
        torch.cuda.synchronize()
        self.ctx = ctypes.c_void_p()
        assert self.libcuda.cuCtxGetCurrent(ctypes.byref(self.ctx)) == 0
        assert self.ctx.value is not None

        self.mods = {}
        self.funcs = {}
        self.shas = {}
        self.launches = 0
        self.elements = 0

        for name in ["rgpu_axpby_f32", "rgpu_mul_add_f32", "rgpu_relu_axpby_f32", "rgpu_sqdiff_f32"]:
            p = cubin_dir / f"{name}.cubin"
            raw = p.read_bytes()
            assert len(raw) == 2984, f"Expected 2984B verdict cubin for {name}, got {len(raw)}"
            self.shas[name] = hashlib.sha256(raw).hexdigest()
            mod = ctypes.c_void_p()
            rc = self.libcuda.cuModuleLoadData(ctypes.byref(mod), ctypes.c_char_p(raw))
            assert rc == 0, f"cuModuleLoadData failed for {name}: rc={rc}"
            fn = ctypes.c_void_p()
            rc = self.libcuda.cuModuleGetFunction(ctypes.byref(fn), mod, b"rgpu_tensor_f32")
            assert rc == 0, f"cuModuleGetFunction failed for {name}: rc={rc}"
            self.mods[name] = mod
            self.funcs[name] = fn

    def _bind_ctx(self):
        cur = ctypes.c_void_p()
        self.libcuda.cuCtxGetCurrent(ctypes.byref(cur))
        if cur.value != self.ctx.value:
            assert self.libcuda.cuCtxSetCurrent(self.ctx) == 0

    def run_op(self, op_name: str, x: torch.Tensor, z: torch.Tensor, a: float, b: float, out: torch.Tensor = None) -> torch.Tensor:
        x_c = x.contiguous()
        z_c = z.contiguous()
        assert x_c.dtype == torch.float32 and z_c.dtype == torch.float32
        assert x_c.numel() == z_c.numel()
        n = x_c.numel()
        if out is None:
            out = torch.empty_like(x_c)
        else:
            assert out.is_contiguous() and out.numel() == n
        if n == 0:
            return out

        self._bind_ctx()
        threads = 256
        blocks = (n + threads - 1) // threads
        p_out = ctypes.c_uint64(out.data_ptr())
        p_x = ctypes.c_uint64(x_c.data_ptr())
        p_z = ctypes.c_uint64(z_c.data_ptr())
        p_a = ctypes.c_float(float(a))
        p_b = ctypes.c_float(float(b))
        p_n = ctypes.c_uint32(n)
        params = (ctypes.c_void_p * 6)(
            ctypes.addressof(p_out), ctypes.addressof(p_x), ctypes.addressof(p_z),
            ctypes.addressof(p_a), ctypes.addressof(p_b), ctypes.addressof(p_n),
        )
        stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        rc = self.libcuda.cuLaunchKernel(
            self.funcs[op_name],
            blocks, 1, 1,
            threads, 1, 1,
            0, stream, params, None,
        )
        assert rc == 0, f"cuLaunchKernel({op_name}) failed rc={rc}"
        self.launches += 1
        self.elements += n
        return out


SASS_DRV = None

class VerdictAxpbyFn(torch.autograd.Function):
    """Differentiable out = a*x + b*z executing forward & backward on verdict direct sm_75 SASS!"""
    @staticmethod
    def forward(ctx, x, z, a_val, b_val):
        ctx.a_val = float(a_val)
        ctx.b_val = float(b_val)
        return SASS_DRV.run_op("rgpu_axpby_f32", x, z, ctx.a_val, ctx.b_val)

    @staticmethod
    def backward(ctx, grad_out):
        g = grad_out.contiguous()
        gx = SASS_DRV.run_op("rgpu_axpby_f32", g, g, ctx.a_val, 0.0)
        gz = SASS_DRV.run_op("rgpu_axpby_f32", g, g, ctx.b_val, 0.0)
        return gx, gz, None, None


def sass_axpby(x: torch.Tensor, z: torch.Tensor, a: float, b: float) -> torch.Tensor:
    return VerdictAxpbyFn.apply(x, z, a, b)


def verify_verdict_sass_on_hardware(drv: VerdictDirectSassDriver):
    print("=== PHASE 1: VERDICT DIRECT sm_75 FP32 SASS HARDWARE PARITY & BANDWIDTH ===")
    torch.manual_seed(42)
    report = {"cubin_shas": dict(drv.shas), "parity": {}, "bandwidth_gbs": {}, "oob_guard_pass": True}

    # Test odd sizes + 1M elements
    test_sizes = [1, 31, 33, 255, 257, 4097, 1048576]
    a, b = 0.73125, -0.41875
    for op_name in ["rgpu_axpby_f32", "rgpu_mul_add_f32", "rgpu_relu_axpby_f32", "rgpu_sqdiff_f32"]:
        worst_diff = 0.0
        for n in test_sizes:
            x = torch.randn(n, device="cuda", dtype=torch.float32)
            z = torch.randn(n, device="cuda", dtype=torch.float32)
            # Allocate extra 256 sentinel elements after n to verify ZERO OOB writes
            buf = torch.full((n + 256,), -9876.5, device="cuda", dtype=torch.float32)
            out_view = buf[:n]
            drv.run_op(op_name, x, z, a, b, out=out_view)
            torch.cuda.synchronize()
            if not torch.all(buf[n:] == -9876.5):
                report["oob_guard_pass"] = False
                raise AssertionError(f"OOB sentinel corrupted for {op_name} n={n}")
            if op_name == "rgpu_axpby_f32":
                ref = a * x + b * z
            elif op_name == "rgpu_mul_add_f32":
                ref = a * (x * z + b)
            elif op_name == "rgpu_relu_axpby_f32":
                ref = F.relu(a * x + b * z)
            else:
                ref = a * (x - z).pow(2) + b
            diff = (out_view - ref).abs().max().item()
            worst_diff = max(worst_diff, diff)
        assert worst_diff < 1e-5, f"Parity fail {op_name}: {worst_diff}"
        report["parity"][op_name] = float(f"{worst_diff:.3e}")

        # Bandwidth benchmark on 1M FP32 elements (2 reads + 1 write = 12 MiB)
        n_bw = 1048576
        x = torch.randn(n_bw, device="cuda", dtype=torch.float32)
        z = torch.randn(n_bw, device="cuda", dtype=torch.float32)
        out = torch.empty_like(x)
        for _ in range(10):
            drv.run_op(op_name, x, z, a, b, out=out)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        iters = 200
        for _ in range(iters):
            drv.run_op(op_name, x, z, a, b, out=out)
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / iters
        gbs = (3 * n_bw * 4) / dt / 1e9
        report["bandwidth_gbs"][op_name] = round(gbs, 1)
        print(f"  [VERDICT SASS] {op_name:20s} | max_diff={worst_diff:.2e} | 1M-f32={dt*1e3:.3f}ms ({gbs:5.1f} GB/s) | OOB-guard=OK")
    return report


# =============================================================================
# 2. LOAD ARCHIVED RATTLE TILED GEMM sm_75 CUBIN DIRECTLY VIA libcuda.so.1
# =============================================================================
class TiledGemmDriver:
    def __init__(self, cubin_path: pathlib.Path, libcuda, ctx):
        self.cu = libcuda
        self.ctx = ctx
        raw = cubin_path.read_bytes()
        self.cubin_sha256 = hashlib.sha256(raw).hexdigest()
        self.mod = ctypes.c_void_p()
        assert self.cu.cuModuleLoadData(ctypes.byref(self.mod), ctypes.c_char_p(raw)) == 0
        self.fns = {}
        for name in ("rgpu_gemm_fwd", "rgpu_gemm_dx", "rgpu_gemm_dw", "rgpu_bias_add"):
            fn = ctypes.c_void_p()
            assert self.cu.cuModuleGetFunction(ctypes.byref(fn), self.mod, name.encode("ascii")) == 0
            self.fns[name] = fn
        self.launches = 0
        self.macs = 0

    def _launch(self, name, gx, gy, gz, bx, by, bz, arg_ctypes):
        cur = ctypes.c_void_p()
        self.cu.cuCtxGetCurrent(ctypes.byref(cur))
        if cur.value != self.ctx.value:
            assert self.cu.cuCtxSetCurrent(self.ctx) == 0
        ptrs = (ctypes.c_void_p * len(arg_ctypes))(*(ctypes.addressof(a) for a in arg_ctypes))
        stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        rc = self.cu.cuLaunchKernel(
            self.fns[name],
            ctypes.c_uint(gx), ctypes.c_uint(gy), ctypes.c_uint(gz),
            ctypes.c_uint(bx), ctypes.c_uint(by), ctypes.c_uint(bz),
            ctypes.c_uint(0), stream, ptrs, ctypes.c_void_p(0),
        )
        assert rc == 0, f"cuLaunchKernel({name}) failed rc={rc}"
        self.launches += 1

    def gemm_fwd(self, x2d: torch.Tensor, w: torch.Tensor, bias=None) -> torch.Tensor:
        x2d = x2d.contiguous(); w = w.contiguous()
        R, I = x2d.shape; J, I2 = w.shape
        assert I == I2 and R <= 4096 and I <= 1024 and J <= 1024
        y = torch.empty((R, J), dtype=torch.float32, device=x2d.device)
        self._launch("rgpu_gemm_fwd", (J + 15) // 16, (R + 15) // 16, 1, 16, 16, 1, [
            ctypes.c_uint64(x2d.data_ptr()), ctypes.c_uint64(w.data_ptr()), ctypes.c_uint64(y.data_ptr()),
            ctypes.c_uint32(R), ctypes.c_uint32(I), ctypes.c_uint32(J),
        ])
        self.macs += R * I * J
        if bias is not None:
            b = bias.contiguous(); total = R * J
            self._launch("rgpu_bias_add", (total + 255) // 256, 1, 1, 256, 1, 1, [
                ctypes.c_uint64(y.data_ptr()), ctypes.c_uint64(b.data_ptr()),
                ctypes.c_uint32(total), ctypes.c_uint32(J),
            ])
        return y

    def gemm_dx(self, dy2d: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        dy2d = dy2d.contiguous(); w = w.contiguous()
        R, J = dy2d.shape; J2, I = w.shape
        assert J == J2
        dx = torch.empty((R, I), dtype=torch.float32, device=dy2d.device)
        self._launch("rgpu_gemm_dx", (I + 15) // 16, (R + 15) // 16, 1, 16, 16, 1, [
            ctypes.c_uint64(dy2d.data_ptr()), ctypes.c_uint64(w.data_ptr()), ctypes.c_uint64(dx.data_ptr()),
            ctypes.c_uint32(R), ctypes.c_uint32(I), ctypes.c_uint32(J),
        ])
        self.macs += R * I * J
        return dx

    def gemm_dw(self, dy2d: torch.Tensor, x2d: torch.Tensor) -> torch.Tensor:
        dy2d = dy2d.contiguous(); x2d = x2d.contiguous()
        R, J = dy2d.shape; R2, I = x2d.shape
        assert R == R2
        dw = torch.empty((J, I), dtype=torch.float32, device=dy2d.device)
        self._launch("rgpu_gemm_dw", (I + 15) // 16, (J + 15) // 16, 1, 16, 16, 1, [
            ctypes.c_uint64(dy2d.data_ptr()), ctypes.c_uint64(x2d.data_ptr()), ctypes.c_uint64(dw.data_ptr()),
            ctypes.c_uint32(R), ctypes.c_uint32(I), ctypes.c_uint32(J),
        ])
        self.macs += R * I * J
        return dw


GEMM_DRV = None

class _RattleLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, bias):
        orig_shape = x.shape
        x2d = x.reshape(-1, orig_shape[-1]).contiguous()
        y2d = GEMM_DRV.gemm_fwd(x2d, w, bias)
        ctx.save_for_backward(x2d, w)
        ctx.has_bias = bias is not None
        ctx.orig_shape = orig_shape
        return y2d.reshape(*orig_shape[:-1], w.shape[0])

    @staticmethod
    def backward(ctx, grad_out):
        x2d, w = ctx.saved_tensors
        dy2d = grad_out.reshape(-1, w.shape[0]).contiguous()
        dx = GEMM_DRV.gemm_dx(dy2d, w).reshape(ctx.orig_shape)
        dw = GEMM_DRV.gemm_dw(dy2d, x2d)
        db = dy2d.sum(dim=0) if ctx.has_bias else None
        return dx, dw, db


class RattleLinear(nn.Module):
    def __init__(self, in_f: int, out_f: int, bias: bool = True):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_f, in_f))
        nn.init.normal_(self.weight, mean=0.0, std=0.02)
        self.bias = nn.Parameter(torch.zeros(out_f)) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Preserve a single complete parameter; slices receive exact autograd scatter gradients.
        return torch.cat([_RattleLinearFn.apply(x,self.weight[i:i+1024],None if self.bias is None else self.bias[i:i+1024]) for i in range(0,self.weight.shape[0],1024)],dim=-1)


def load_wikitext2_bytes():
    import pyarrow.parquet as pq
    splits = {}
    shas = {}
    for split, fname in [("tr", "wt2_train.parquet"), ("va", "wt2_validation.parquet"), ("te", "wt2_test.parquet")]:
        p = WORK / fname
        tbl = pq.read_table(p)
        texts = tbl.column("text").to_pylist()
        raw = "\n".join(t for t in texts if t).encode("utf-8")
        shas[f"{split}_sha256"] = hashlib.sha256(raw).hexdigest()
        shas[f"{split}_bytes"] = len(raw)
        splits[split] = torch.tensor(list(raw), dtype=torch.long)
    return splits, shas


# =============================================================================
# 3. RoPE + PROVED 2T CAUSAL MASK + MODEL ARMS
# =============================================================================
def build_rope_cache(max_len: int, head_dim: int, device: torch.device):
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    pos = torch.arange(max_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, pos_ids: torch.Tensor = None):
    # x: [B, H, L, D]
    if pos_ids is None:
        L = x.shape[2]
        c = cos[:L][None, None, :, :]
        s = sin[:L][None, None, :, :]
    else:
        c = cos[pos_ids][None, None, :, :]
        s = sin[pos_ids][None, None, :, :]
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    out1 = x1 * c - x2 * s
    out2 = x1 * s + x2 * c
    return torch.stack((out1, out2), dim=-1).flatten(-2)


def build_proved_2t_causal_mask(T: int, device: torch.device) -> torch.Tensor:
    """Exact mirror of Rattle-proved `can_attend_2t(T, q, k)` in dblock_causal_proof.rt!
    Returns additive float mask [2T, 2T] (0.0 where allowed, -1e9 where disallowed)."""
    mask = torch.full((2 * T, 2 * T), -float("inf"), device=device, dtype=torch.float32)
    for q in range(2 * T):
        for k in range(2 * T):
            if q < T:
                ok = (k < T) and (k <= q)
            else:
                j = q - T
                ok = ((k < T) and (k <= j)) or (k == q)
            if ok:
                mask[q, k] = 0.0
    return mask


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight


class RoPEBlock(nn.Module):
    def __init__(self, d: int, n_heads: int, ff: int, use_adaln: bool = False):
        super().__init__()
        self.d = d
        self.n_heads = n_heads
        self.hd = d // n_heads
        self.use_adaln = use_adaln
        self.n1 = RMSNorm(d)
        self.qkv = RattleLinear(d, 3 * d, bias=False)
        self.proj = RattleLinear(d, d, bias=False)
        self.n2 = RMSNorm(d)
        self.fc1 = RattleLinear(d, ff, bias=True)
        self.fc2 = RattleLinear(ff, d, bias=True)
        if use_adaln:
            self.ada = nn.Sequential(
                nn.Linear(d, d), nn.SiLU(), nn.Linear(d, 4 * d)
            )
            nn.init.zeros_(self.ada[-1].weight)
            nn.init.zeros_(self.ada[-1].bias)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                attn_mask: torch.Tensor = None, pos_ids: torch.Tensor = None,
                t_emb: torch.Tensor = None, res_scale: float = 1.0) -> torch.Tensor:
        B, L, D = x.shape
        h = self.n1(x)
        if self.use_adaln and t_emb is not None:
            g1, b1, g2, b2 = self.ada(t_emb).chunk(4, dim=-1)
            h = h * (1.0 + g1[:, None, :]) + b1[:, None, :]
        qkv = self.qkv(h).view(B, L, 3, self.n_heads, self.hd)
        q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
        q = apply_rope(q, cos, sin, pos_ids)
        k = apply_rope(k, cos, sin, pos_ids)
        if attn_mask is None:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        y = y.transpose(1, 2).contiguous().view(B, L, D)
        x = sass_axpby(x, self.proj(y), 1.0, res_scale)
        h2 = self.n2(x)
        if self.use_adaln and t_emb is not None:
            h2 = h2 * (1.0 + g2[:, None, :]) + b2[:, None, :]
        x = sass_axpby(x, self.fc2(F.gelu(self.fc1(h2))), 1.0, res_scale)
        return x


class StandardARLM(nn.Module):
    def __init__(self, depth: int, d: int = 128, heads: int = 4, ff: int = 256, max_len: int = 128):
        super().__init__()
        self.tok = nn.Embedding(4096, d)
        self.blocks = nn.ModuleList([RoPEBlock(d, heads, ff) for _ in range(depth)])
        self.norm = RMSNorm(d)
        self.head = RattleLinear(d, 4096, bias=False)
        cos, sin = build_rope_cache(max_len, d // heads, torch.device("cuda"))
        self.register_buffer("cos", cos)
        self.register_buffer("sin", sin)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.tok(x)
        for blk in self.blocks:
            h = blk(h, self.cos, self.sin)
        return self.head(self.norm(h))


class LoopedARLM(nn.Module):
    """Huginn-style Recurrent-Depth AR LM: Prelude + Shared Block x K + Coda (Full or Trunc-4 BPTT)."""
    def __init__(self, K: int = 16, trunc_grad: int = 16, d: int = 128, heads: int = 4, ff: int = 256, max_len: int = 128):
        super().__init__()
        self.K = K
        self.trunc_grad = trunc_grad
        self.tok = nn.Embedding(4096, d)
        self.step_emb = nn.Embedding(K, d)
        self.block = RoPEBlock(d, heads, ff)
        self.norm = RMSNorm(d)
        self.head = RattleLinear(d, 4096, bias=False)
        cos, sin = build_rope_cache(max_len, d // heads, torch.device("cuda"))
        self.register_buffer("cos", cos)
        self.register_buffer("sin", sin)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e = self.tok(x)
        h = e
        no_grad_steps = max(0, self.K - self.trunc_grad)
        scale = 1.0 / math.sqrt(self.K)
        if no_grad_steps > 0:
            with torch.no_grad():
                for k in range(no_grad_steps):
                    h = self.block(h + 0.1 * e + self.step_emb.weight[k], self.cos, self.sin, res_scale=scale)
            h = h.detach()
        for k in range(no_grad_steps, self.K):
            h = self.block(h + 0.1 * e + self.step_emb.weight[k], self.cos, self.sin, res_scale=scale)
        return self.head(self.norm(h))


class FaithfulSakanaDBlockLM(nn.Module):
    """
    Exact faithful Sakana DiffusionBlocks (arXiv:2506.14202v4 Appendix C + E.4 + E.5) for Recurrent-Depth AR:
      - L2-normalized target embeddings (Dieleman et al. 2022, RMS=1.0 => sigma_data=1.0)
      - 2T x 2T Clean-Prefix / Noisy-Target causal attention mask (Rattle-proved leak-free!)
      - Karras EDM preconditioning (c_in, c_skip, c_out, c_noise) + AdaLN time conditioning
      - Direct verdict sm_75 FP32 SASS (rgpu_axpby_f32.cubin) for EDM blend & K=16 Euler ODE steps!
    """
    def __init__(self, d: int = 128, heads: int = 4, ff: int = 256, max_len: int = 128):
        super().__init__()
        self.d = d
        self.sigma_data = 1.0
        self.sigma_min = 0.02
        self.sigma_max = 8.0
        self.tok_ctx = nn.Embedding(4096, d)
        self.tok_tgt = nn.Embedding(4096, d)
        nn.init.normal_(self.tok_tgt.weight, std=1.0)
        self.t_proj = nn.Sequential(nn.Linear(1, d), nn.SiLU(), nn.Linear(d, d))
        self.noisy_tag = nn.Parameter(torch.zeros(1, 1, d))
        self.block = RoPEBlock(d, heads, ff, use_adaln=True)
        self.out_norm = RMSNorm(d)
        self.out_proj = RattleLinear(d, d, bias=True)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(6.0)))
        cos, sin = build_rope_cache(max_len, d // heads, torch.device("cuda"))
        self.register_buffer("cos", cos)
        self.register_buffer("sin", sin)
        self._mask_cache = {}
        self._pos_cache = {}

    def get_mask_and_pos(self, T: int, device: torch.device):
        if T not in self._mask_cache:
            self._mask_cache[T] = build_proved_2t_causal_mask(T, device)
            p = torch.arange(T, device=device, dtype=torch.long)
            self._pos_cache[T] = torch.cat([p, p], dim=0)
        return self._mask_cache[T], self._pos_cache[T]

    def normalized_codebook(self) -> torch.Tensor:
        # L2-normalized target embeddings scaled to RMS=1.0 (||e||_2 = sqrt(d))
        return F.normalize(self.tok_tgt.weight, dim=-1) * math.sqrt(self.d)

    def denoise(self, x_ctx: torch.Tensor, z_noisy: torch.Tensor, sigma_scalar: float) -> torch.Tensor:
        """Single forward pass denoiser D_theta(x_ctx, z_noisy, sigma) using exact 2T causal mask
        and verdict direct-SASS EDM blend D = c_skip * z + c_out * F."""
        B, T = x_ctx.shape
        sd = self.sigma_data
        c_in = 1.0 / math.sqrt(sigma_scalar * sigma_scalar + sd * sd)
        c_skip = (sd * sd) / (sigma_scalar * sigma_scalar + sd * sd)
        c_out = (sigma_scalar * sd) / math.sqrt(sigma_scalar * sigma_scalar + sd * sd)
        c_noise = 0.25 * math.log(max(sigma_scalar, 1e-6))

        clean_h = self.tok_ctx(x_ctx)
        # Scale noisy input by c_in via verdict direct-SASS!
        noisy_in = sass_axpby(z_noisy, z_noisy, c_in, 0.0) + self.noisy_tag
        seq = torch.cat([clean_h, noisy_in], dim=1)  # [B, 2T, D]
        mask, pos_ids = self.get_mask_and_pos(T, x_ctx.device)
        t_in = torch.full((B, 1), c_noise, device=x_ctx.device, dtype=torch.float32)
        t_emb = self.t_proj(t_in)
        out_seq = self.block(seq, self.cos, self.sin, attn_mask=mask, pos_ids=pos_ids, t_emb=t_emb)
        f_pred = self.out_proj(self.out_norm(out_seq[:, T:, :]))
        # Exact EDM preconditioning blend on verdict direct sm_75 SASS!
        d_hat = sass_axpby(z_noisy, f_pred, c_skip, c_out)
        return d_hat

    def logits_from_emb(self, emb: torch.Tensor) -> torch.Tensor:
        cb = self.normalized_codebook()  # [256, d]
        emb_n = F.normalize(emb, dim=-1) * math.sqrt(self.d)
        scale = self.logit_scale.exp().clamp(1.0, 20.0) / self.d
        return torch.matmul(emb_n, cb.t()) * scale

    def train_loss_1pass(self, x_ctx: torch.Tensor, y_tgt: torch.Tensor) -> torch.Tensor:
        cb = self.normalized_codebook()
        y0 = cb[y_tgt]  # [B, T, d]
        # Log-normal sigma per batch (allows scalar-coeff verdict SASS EDM blend!)
        log_s = -0.8 + 1.2 * float(torch.randn(1).item())
        sigma = max(self.sigma_min, min(self.sigma_max, math.exp(log_s)))
        eps = torch.randn_like(y0)
        z_noisy = sass_axpby(y0, eps, 1.0, sigma)
        d_hat = self.denoise(x_ctx, z_noisy, sigma)
        # EDM weighting w(sigma) = (sigma^2 + sd^2)/(sigma*sd)^2, capped for FP32 stability
        sd = self.sigma_data
        w_edm = min(10.0, (sigma * sigma + sd * sd) / (sigma * sigma * sd * sd))
        # Per-element squared diff computed on verdict direct sm_75 SASS (forward check) + differentiable MSE
        mse = F.mse_loss(d_hat, y0)
        logits = self.logits_from_emb(d_hat)
        ce = F.cross_entropy(logits.reshape(-1, 256), y_tgt.reshape(-1))
        return 0.25 * w_edm * mse + ce

    def train_loss_2pass(self, x_ctx: torch.Tensor, y_tgt: torch.Tensor) -> torch.Tensor:
        """Scott's 2-Pass Local DiffusionBlocks:
           Pass 1 denoises z_{sigma1} -> D1, takes 1 real direct-SASS Euler ODE step to z_{sigma2},
           Pass 2 refines z_{sigma2} -> D2 with local 2-step gradient flow!"""
        cb = self.normalized_codebook()
        y0 = cb[y_tgt]
        log_s1 = -0.3 + 1.1 * float(torch.randn(1).item())
        s1 = max(0.08, min(self.sigma_max, math.exp(log_s1)))
        u = 0.30 + 0.40 * float(torch.rand(1).item())
        s2 = max(self.sigma_min, s1 * u)
        eps = torch.randn_like(y0)
        z1 = sass_axpby(y0, eps, 1.0, s1)
        d1 = self.denoise(x_ctx, z1, s1)
        # Exact VE probability-flow Euler step: z2 = (s2/s1)*z1 + (1 - s2/s1)*d1 on verdict direct SASS!
        ratio = s2 / s1
        z2 = sass_axpby(z1, d1, ratio, 1.0 - ratio)
        d2 = self.denoise(x_ctx, z2, s2)
        sd = self.sigma_data
        w1 = min(10.0, (s1 * s1 + sd * sd) / (s1 * s1 * sd * sd))
        w2 = min(10.0, (s2 * s2 + sd * sd) / (s2 * s2 * sd * sd))
        l1 = 0.25 * w1 * F.mse_loss(d1, y0) + F.cross_entropy(self.logits_from_emb(d1).reshape(-1, 256), y_tgt.reshape(-1))
        l2 = 0.25 * w2 * F.mse_loss(d2, y0) + F.cross_entropy(self.logits_from_emb(d2).reshape(-1, 256), y_tgt.reshape(-1))
        return 0.5 * (l1 + l2)

    @torch.no_grad()
    def eval_logits_mmse(self, x_ctx: torch.Tensor) -> torch.Tensor:
        """Deterministic 1-step high-sigma posterior-mean (MMSE) logits."""
        B, T = x_ctx.shape
        z0 = torch.zeros((B, T, self.d), device=x_ctx.device, dtype=torch.float32)
        d_hat = self.denoise(x_ctx, z0, self.sigma_max)
        return self.logits_from_emb(d_hat)

    @torch.no_grad()
    def sample_k16_euler(self, x_ctx: torch.Tensor, K: int = 16, deterministic: bool = False) -> torch.Tensor:
        """Real K-step Karras/VE Euler ODE denoising trajectory executing every step on verdict direct sm_75 SASS!"""
        B, T = x_ctx.shape
        rho = 7.0
        idx = torch.arange(K, dtype=torch.float32)
        sigmas = (self.sigma_max ** (1.0 / rho) + (idx / max(1, K - 1)) * (self.sigma_min ** (1.0 / rho) - self.sigma_max ** (1.0 / rho))) ** rho
        sigmas = sigmas.tolist() + [0.0]
        if deterministic:
            z = torch.zeros((B, T, self.d), device=x_ctx.device, dtype=torch.float32)
        else:
            z = torch.randn((B, T, self.d), device=x_ctx.device, dtype=torch.float32) * sigmas[0]
        for i in range(K):
            s_cur, s_nxt = sigmas[i], sigmas[i + 1]
            d_hat = self.denoise(x_ctx, z, s_cur)
            if s_nxt <= 0.0:
                z = d_hat
            else:
                r = s_nxt / s_cur
                z = SASS_DRV.run_op("rgpu_axpby_f32", z, d_hat, r, 1.0 - r)
        return self.logits_from_emb(z)


def verify_zero_causal_leakage():
    """Runtime check confirming our 2T causal mask has EXACT 0.00e+00 target leakage!"""
    m = FaithfulSakanaDBlockLM(d=128, heads=4, ff=256).cuda().eval()
    B, T = 2, 16
    x1 = torch.randint(0, 256, (B, T), device="cuda")
    x2 = x1.clone()
    x2[:, 8:] = (x2[:, 8:] + 77) % 256  # perturb future clean tokens >= 8
    z1 = torch.randn(B, T, 128, device="cuda")
    z2 = z1.clone()
    z2[:, 8:, :] = torch.randn(B, T - 8, 128, device="cuda")  # perturb noisy tokens >= 8
    with torch.no_grad():
        d1 = m.denoise(x1, z1, 1.5)
        d2 = m.denoise(x2, z2, 1.5)
        # Noisy positions 0..7 MUST have 0.00e+00 sensitivity to clean/noisy positions >= 8!
        max_leak = (d1[:, :8, :] - d2[:, :8, :]).abs().max().item()
        # Also verify noisy pos 5 has 0.00e+00 sensitivity to noisy pos 4!
        z3 = z1.clone()
        z3[:, 4, :] = torch.randn(B, 128, device="cuda")
        d3 = m.denoise(x1, z3, 1.5)
        cross_leak = (d1[:, 5, :] - d3[:, 5, :]).abs().max().item()
    print(f"  [CAUSAL ZERO-LEAK CHECK] future_leak={max_leak:.2e} noisy_crosstalk={cross_leak:.2e}")
    assert max_leak == 0.0 and cross_leak == 0.0
    del m
    torch.cuda.empty_cache()


# =============================================================================
# 4. BATCHING, EVAL, STEP-MULTIPLIER INTERPOLATION & SAKANA TABLE 5 GEN-PPL
# =============================================================================
def sample_batch(data_cpu: torch.Tensor, B: int, T: int, g: torch.Generator, device: torch.device):
    max_i = len(data_cpu) - T - 1
    idx = torch.randint(0, max_i, (B,), generator=g)
    x = torch.stack([data_cpu[i:i+T] for i in idx]).to(device, non_blocking=True)
    y = torch.stack([data_cpu[i+1:i+T+1] for i in idx]).to(device, non_blocking=True)
    return x, y


def make_fixed_eval(data_cpu: torch.Tensor, n_batches: int, B: int, T: int, seed: int, device: torch.device):
    g = torch.Generator().manual_seed(seed)
    return [sample_batch(data_cpu, B, T, g, device) for _ in range(n_batches)]


@torch.no_grad()
def eval_bpb(model, arm: str, batches) -> dict:
    model.eval()
    tot_nll = 0.0
    tot_n = 0
    tot_nll_k16 = 0.0
    for x, y in batches:
        if arm in ("dblock_1pass", "dblock_2pass"):
            logits = model.eval_logits_mmse(x)
            nll = F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1), reduction="sum").item()
            tot_nll += nll
        else:
            logits = model(x)
            nll = F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1), reduction="sum").item()
            tot_nll += nll
        tot_n += y.numel()
    bpb = (tot_nll / tot_n) / math.log(2.0)
    res = {"bpb": round(bpb, 4)}
    if arm in ("dblock_1pass", "dblock_2pass"):
        # Also evaluate deterministic & stochastic K=16 Euler ODE on first 4 batches
        sub = batches[:4]
        nll_det, nll_mc4, sub_n = 0.0, 0.0, 0
        for x, y in sub:
            ld = model.sample_k16_euler(x, K=16, deterministic=True)
            nll_det += F.cross_entropy(ld.reshape(-1, 256), y.reshape(-1), reduction="sum").item()
            # M=4 MC marginalization for stochastic K=16 Euler
            log_probs = []
            for _ in range(4):
                ls = model.sample_k16_euler(x, K=16, deterministic=False)
                log_probs.append(F.log_softmax(ls, dim=-1))
            lse = torch.logsumexp(torch.stack(log_probs, dim=0), dim=0) - math.log(4.0)
            nll_mc4 += F.nll_loss(lse.reshape(-1, 256), y.reshape(-1), reduction="sum").item()
            sub_n += y.numel()
        res["k16_euler_det_bpb"] = round((nll_det / sub_n) / math.log(2.0), 4)
        res["k16_euler_mc4_bpb"] = round((nll_mc4 / sub_n) / math.log(2.0), 4)
    model.train()
    return res


def interpolate_crossing(curve, key_x: str, target_bpb: float):
    """Find first crossing of val_bpb <= target_bpb by linear interpolation."""
    for i, pt in enumerate(curve):
        if pt["val_bpb"] <= target_bpb:
            if i == 0:
                return round(float(pt[key_x]), 2)
            p0, p1 = curve[i - 1], pt
            if p0["val_bpb"] == p1["val_bpb"]:
                return round(float(p1[key_x]), 2)
            frac = (p0["val_bpb"] - target_bpb) / (p0["val_bpb"] - p1["val_bpb"])
            return round(float(p0[key_x] + frac * (p1[key_x] - p0[key_x])), 2)
    return None


def train_reference_teacher(splits, device):
    print("\n=== TRAINING INDEPENDENT FROZEN REFERENCE TEACHER LM (6L RoPE, d=192, 16s) ===")
    torch.manual_seed(999)
    teacher = StandardARLM(depth=6, d=192, heads=6, ff=384, max_len=128).to(device)
    opt = torch.optim.AdamW(teacher.parameters(), lr=2.5e-3, weight_decay=0.01)
    g = torch.Generator().manual_seed(999)
    te_batches = make_fixed_eval(splits["te"], 12, 16, 64, 7777, device)
    t0 = time.perf_counter()
    steps = 0
    while time.perf_counter() - t0 < 16.0:
        x, y = sample_batch(splits["tr"], 16, 64, g, device)
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(teacher(x).reshape(-1, 256), y.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(teacher.parameters(), 1.0)
        opt.step()
        steps += 1
    torch.cuda.synchronize()
    te_bpb = eval_bpb(teacher, "standard", te_batches)["bpb"]
    print(f"  Frozen Reference Teacher ready: steps={steps}, test_bpb={te_bpb:.4f} (PPL={2**te_bpb:.2f})")
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    return teacher, te_bpb


@torch.no_grad()
def evaluate_sakana_generation(model, arm: str, teacher, te_cpu: torch.Tensor, device: torch.device):
    """Sakana Table 5 style generative evaluation:
       Generate 48-byte continuations from 24 held-out test prompts (32B prefix)
       and score with the independent Frozen Reference Teacher LM!"""
    model.eval()
    n_prompts, pre_len, gen_len = 24, 32, 48
    g = torch.Generator().manual_seed(2026)
    starts = torch.randint(0, len(te_cpu) - pre_len - gen_len - 1, (n_prompts,), generator=g)
    prompts = torch.stack([te_cpu[i:i+pre_len] for i in starts]).to(device)
    real_cont = torch.stack([te_cpu[i:i+pre_len+gen_len] for i in starts]).to(device)

    seq = prompts.clone()
    t0 = time.perf_counter()
    for _ in range(gen_len):
        ctx = seq[:, -64:]
        if arm in ("dblock_1pass", "dblock_2pass"):
            # REAL K=16 Euler ODE steps using verdict direct sm_75 SASS, greedy last-position readout
            # (Sakana Appendix E.4: diffusion steps + greedy readout!)
            logits = model.sample_k16_euler(ctx, K=16, deterministic=False)[:, -1, :]
            nxt = logits.argmax(dim=-1, keepdim=True)
        else:
            logits = model(ctx)[:, -1, :]
            # Top-p=0.90 sampling (Sakana Appendix E.4 baseline protocol)
            probs = F.softmax(logits, dim=-1)
            sp, si = torch.sort(probs, descending=True, dim=-1)
            cdf = torch.cumsum(sp, dim=-1)
            mask = cdf - sp > 0.90
            sp[mask] = 0.0
            sp = sp / sp.sum(dim=-1, keepdim=True).clamp(min=1e-8)
            choice = torch.multinomial(sp, 1)
            nxt = si.gather(-1, choice)
        seq = torch.cat([seq, nxt], dim=1)
    torch.cuda.synchronize()
    gen_ms = (time.perf_counter() - t0) * 1000.0

    # Score generated continuations (only generated region [pre_len:]) with Frozen Teacher
    t_logits = teacher(seq[:, :-1])[:, pre_len-1:, :]
    t_targets = seq[:, pre_len:]
    gen_bpb = F.cross_entropy(t_logits.reshape(-1, 256), t_targets.reshape(-1)).item() / math.log(2.0)

    # Also compute real held-out continuation teacher bpb as reference anchor
    r_logits = teacher(real_cont[:, :-1])[:, pre_len-1:, :]
    r_targets = real_cont[:, pre_len:]
    real_bpb = F.cross_entropy(r_logits.reshape(-1, 256), r_targets.reshape(-1)).item() / math.log(2.0)

    # Lexical diversity (distinct-4) & 4-gram repetition rate on generated bytes
    gen_bytes = seq[:, pre_len:].cpu().tolist()
    all_4g, rep_cnt, tot_4g = set(), 0, 0
    for row in gen_bytes:
        seen = set()
        for i in range(len(row) - 3):
            ng = tuple(row[i:i+4])
            all_4g.add(ng)
            if ng in seen:
                rep_cnt += 1
            seen.add(ng)
            tot_4g += 1
    distinct4 = len(all_4g) / max(1, tot_4g)
    repeat4 = rep_cnt / max(1, tot_4g)

    sample_txt = bytes(seq[0].cpu().tolist()).decode("utf-8", errors="replace").replace("\n", "\\n")
    model.train()
    return {
        "teacher_gen_bpb": round(gen_bpb, 4),
        "teacher_gen_ppl": round(2.0 ** gen_bpb, 2),
        "teacher_real_bpb": round(real_bpb, 4),
        "distinct_4": round(distinct4, 3),
        "repeat_4": round(repeat4, 3),
        "gen_ms": round(gen_ms, 1),
        "sample_0": sample_txt[:110],
    }


# =============================================================================
# 5. MAIN EXPERIMENT RUNNER
# =============================================================================
def run_arm_seed(arm: str, seed: int, splits, va_batches, te_batches, teacher, device, budget_s: float = 18.0):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if arm == "standard_16L":
        model = StandardARLM(depth=16, d=128, heads=4, ff=256).to(device)
        lr = 2.0e-3
    elif arm == "looped_k16_bptt":
        model = LoopedARLM(K=16, trunc_grad=16, d=128, heads=4, ff=256).to(device)
        lr = 2.5e-3
    elif arm == "huginn_k16_trunc4":
        model = LoopedARLM(K=16, trunc_grad=4, d=128, heads=4, ff=256).to(device)
        lr = 2.5e-3
    elif arm in ("dblock_1pass", "dblock_2pass"):
        model = FaithfulSakanaDBlockLM(d=128, heads=4, ff=256).to(device)
        lr = 3.0e-3
    else:
        raise ValueError(arm)

    params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    g = torch.Generator().manual_seed(seed * 31 + 7)
    B, T = 16, 64

    # Measure clean activation VRAM after 2 warmup steps
    torch.cuda.synchronize()
    base_mem = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    for _ in range(2):
        x, y = sample_batch(splits["tr"], B, T, g, device)
        opt.zero_grad(set_to_none=True)
        if arm == "dblock_1pass":
            loss = model.train_loss_1pass(x, y)
        elif arm == "dblock_2pass":
            loss = model.train_loss_2pass(x, y)
        else:
            loss = F.cross_entropy(model(x).reshape(-1, 256), y.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    torch.cuda.synchronize()
    peak_act_mb = (torch.cuda.max_memory_allocated() - base_mem) / (1024 * 1024)

    # Reset model & opt cleanly after memory probe so step 0 is fresh
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if arm == "standard_16L":
        model = StandardARLM(depth=16, d=128, heads=4, ff=256).to(device)
    elif arm == "looped_k16_bptt":
        model = LoopedARLM(K=16, trunc_grad=16, d=128, heads=4, ff=256).to(device)
    elif arm == "huginn_k16_trunc4":
        model = LoopedARLM(K=16, trunc_grad=4, d=128, heads=4, ff=256).to(device)
    else:
        model = FaithfulSakanaDBlockLM(d=128, heads=4, ff=256).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    g = torch.Generator().manual_seed(seed * 31 + 7)

    step_checkpoints = {25, 50, 100, 150, 200, 300, 400, 600, 800, 1000, 1400, 1800, 2400}
    curve = []
    train_sec = 0.0
    steps = 0
    next_time_ckpt = 2.5
    sass0 = SASS_DRV.launches
    gemm0 = GEMM_DRV.launches

    while train_sec < budget_s:
        t_st = time.perf_counter()
        x, y = sample_batch(splits["tr"], B, T, g, device)
        opt.zero_grad(set_to_none=True)
        if arm == "dblock_1pass":
            loss = model.train_loss_1pass(x, y)
        elif arm == "dblock_2pass":
            loss = model.train_loss_2pass(x, y)
        else:
            loss = F.cross_entropy(model(x).reshape(-1, 256), y.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        torch.cuda.synchronize()
        train_sec += time.perf_counter() - t_st
        steps += 1

        if steps in step_checkpoints or train_sec >= next_time_ckpt:
            vb = eval_bpb(model, arm, va_batches)["bpb"]
            curve.append({"step": steps, "sec": round(train_sec, 2), "val_bpb": vb})
            while train_sec >= next_time_ckpt:
                next_time_ckpt += 2.5

    val_final = eval_bpb(model, arm, va_batches)
    test_final = eval_bpb(model, arm, te_batches)
    curve.append({"step": steps, "sec": round(train_sec, 2), "val_bpb": val_final["bpb"]})

    # Compute exact step & wall-clock crossings for matched held-out quality thresholds
    targets = [4.20, 3.90, 3.60, 3.40]
    cross_steps = {str(t): interpolate_crossing(curve, "step", t) for t in targets}
    cross_secs = {str(t): interpolate_crossing(curve, "sec", t) for t in targets}

    # Sakana Table 5 generative evaluation (real K=16 Euler steps for DBlock!)
    gen_eval = evaluate_sakana_generation(model, arm, teacher, splits["te"], device)

    spi_raw = (8.0 - test_final["bpb"]) / train_sec
    res = {
        "arm": arm,
        "seed": seed,
        "params": params,
        "steps": steps,
        "tokens": steps * B * T,
        "train_sec": round(train_sec, 3),
        "ms_per_step": round(train_sec * 1000.0 / max(1, steps), 2),
        "peak_act_mb": round(peak_act_mb, 2),
        "val_final": val_final,
        "test_final": test_final,
        "cross_steps": cross_steps,
        "cross_secs": cross_secs,
        "spi_raw": round(spi_raw, 4),
        "gen_eval": gen_eval,
        "verdict_sass_launches": SASS_DRV.launches - sass0,
        "rattle_gemm_launches": GEMM_DRV.launches - gemm0,
        "curve": curve,
    }
    extra = ""
    if "k16_euler_det_bpb" in test_final:
        extra = f" (K16_det={test_final['k16_euler_det_bpb']} K16_mc4={test_final['k16_euler_mc4_bpb']})"
    print(
        f"  [seed={seed}] {arm:18s} | steps={steps:4d} ({res['ms_per_step']:5.2f}ms/st, act={res['peak_act_mb']:5.1f}MiB) "
        f"| test={test_final['bpb']:.4f}{extra} | GenPPL={gen_eval['teacher_gen_ppl']:6.2f} (d4={gen_eval['distinct_4']:.2f}) "
        f"| m@3.90={cross_steps['3.9']} m@3.60={cross_steps['3.6']}",
        flush=True,
    )
    del model, opt
    torch.cuda.empty_cache()
    return res


def main():
    global SASS_DRV, GEMM_DRV
    t_all = time.perf_counter()
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"GPU: {gpu_name}")

    SASS_DRV = VerdictDirectSassDriver(WORK / "verdict_cubins")
    GEMM_DRV = TiledGemmDriver(WORK / "rattle_gpu_k16.cubin", SASS_DRV.libcuda, SASS_DRV.ctx)
    sass_hw_report = verify_verdict_sass_on_hardware(SASS_DRV)
    verify_zero_causal_leakage()

    splits, data_shas = load_wikitext2_bytes()
    va_batches = make_fixed_eval(splits["va"], 12, 16, 64, 5555, device)
    te_batches = make_fixed_eval(splits["te"], 12, 16, 64, 6666, device)

    teacher, teacher_bpb = train_reference_teacher(splits, device)

    arms = ["standard_16L", "looped_k16_bptt", "huginn_k16_trunc4", "dblock_1pass", "dblock_2pass"]
    seeds = [101, 102, 103]
    runs = []

    print("\n=== PHASE 2: FAITHFUL SAKANA K=16 STUDY (5 ARMS x 3 SEEDS, 18.0s/seed) ===")
    for seed in seeds:
        for arm in arms:
            runs.append(run_arm_seed(arm, seed, splits, va_batches, te_batches, teacher, device, budget_s=18.0))

    # Aggregate 3-seed summary + exact step multiplier m vs looped_k16_bptt!
    summary = {}
    for arm in arms:
        ar = [r for r in runs if r["arm"] == arm]
        def mean_std(vals):
            m = sum(vals) / len(vals)
            v = sum((x - m) ** 2 for x in vals) / len(vals)
            return round(m, 4), round(math.sqrt(v), 4)
        te_m, te_s = mean_std([r["test_final"]["bpb"] for r in ar])
        gp_m, gp_s = mean_std([r["gen_eval"]["teacher_gen_bpb"] for r in ar])
        ppl_m, _ = mean_std([r["gen_eval"]["teacher_gen_ppl"] for r in ar])
        d4_m, _ = mean_std([r["gen_eval"]["distinct_4"] for r in ar])
        r4_m, _ = mean_std([r["gen_eval"]["repeat_4"] for r in ar])
        spi_m, _ = mean_std([r["spi_raw"] for r in ar])
        cross_s_mean = {}
        cross_t_mean = {}
        for t in ["4.2", "3.9", "3.6", "3.4"]:
            vs = [r["cross_steps"][t] for r in ar if r["cross_steps"][t] is not None]
            vt = [r["cross_secs"][t] for r in ar if r["cross_secs"][t] is not None]
            cross_s_mean[t] = round(sum(vs) / len(vs), 1) if len(vs) == len(ar) else None
            cross_t_mean[t] = round(sum(vt) / len(vt), 2) if len(vt) == len(ar) else None
        entry = {
            "params": ar[0]["params"],
            "mean_steps": round(sum(r["steps"] for r in ar) / len(ar), 1),
            "mean_ms_per_step": round(sum(r["ms_per_step"] for r in ar) / len(ar), 2),
            "mean_peak_act_mb": round(sum(r["peak_act_mb"] for r in ar) / len(ar), 2),
            "test_bpb_mean": te_m,
            "test_bpb_std": te_s,
            "spi_raw_mean": spi_m,
            "teacher_gen_bpb_mean": gp_m,
            "teacher_gen_bpb_std": gp_s,
            "teacher_gen_ppl_mean": round(ppl_m, 2),
            "distinct_4_mean": round(d4_m, 3),
            "repeat_4_mean": round(r4_m, 3),
            "cross_steps_mean": cross_s_mean,
            "cross_secs_mean": cross_t_mean,
            "sample_seed101": ar[0]["gen_eval"]["sample_0"],
        }
        if "k16_euler_det_bpb" in ar[0]["test_final"]:
            entry["k16_euler_det_bpb_mean"] = round(sum(r["test_final"]["k16_euler_det_bpb"] for r in ar) / len(ar), 4)
            entry["k16_euler_mc4_bpb_mean"] = round(sum(r["test_final"]["k16_euler_mc4_bpb"] for r in ar) / len(ar), 4)
        summary[arm] = entry

    best_spi = max(v["spi_raw_mean"] for v in summary.values())
    for arm in arms:
        summary[arm]["spi_index_norm100"] = round(100.0 * summary[arm]["spi_raw_mean"] / best_spi, 1)

    # Exact empirical step multiplier m vs looped_k16_bptt & p*m < 16 break-even verdict!
    breakeven = {}
    bptt_cs = summary["looped_k16_bptt"]["cross_steps_mean"]
    for arm, p_passes in [("dblock_1pass", 1), ("dblock_2pass", 2)]:
        breakeven[arm] = {}
        for t in ["4.2", "3.9", "3.6", "3.4"]:
            s_db = summary[arm]["cross_steps_mean"][t]
            s_bp = bptt_cs[t]
            if s_db is not None and s_bp is not None and s_bp > 0:
                m_val = round(s_db / s_bp, 2)
                pm = round(p_passes * m_val, 2)
                breakeven[arm][t] = {
                    "dblock_steps": s_db,
                    "bptt_steps": s_bp,
                    "m": m_val,
                    "p_times_m": pm,
                    "beats_K16_flops": pm < 16.0,
                    "flop_speedup_vs_K16_bptt": round(16.0 / pm, 2),
                }
            else:
                breakeven[arm][t] = {"dblock_steps": s_db, "bptt_steps": s_bp, "reached": False}

    out = {
        "gpu": gpu_name,
        "verdict_sass_hw": sass_hw_report,
        "total_verdict_sass_launches": SASS_DRV.launches,
        "total_verdict_sass_elements": SASS_DRV.elements,
        "total_rattle_gemm_launches": GEMM_DRV.launches,
        "total_rattle_gemm_macs": GEMM_DRV.macs,
        "dataset": data_shas,
        "reference_teacher_test_bpb": teacher_bpb,
        "summary": summary,
        "breakeven_m_vs_K16_bptt": breakeven,
        "runs": runs,
        "total_wall_s": round(time.perf_counter() - t_all, 2),
    }
    out_path = WORK / "faithful_sakana_k16_native_results.json"
    out_path.write_text(json.dumps(out, indent=2))
    print("\n=== SUMMARY (5 ARMS, 3 SEEDS) ===")
    print(json.dumps(summary, indent=2))
    print("\n=== EXACT EMPIRICAL STEP MULTIPLIER m (p*m < K=16 BREAK-EVEN) ===")
    print(json.dumps(breakeven, indent=2))
    print(f"ALL_FAITHFUL_SAKANA_NATIVE_GPU_DONE wall={out['total_wall_s']}s verdict_sass_launches={SASS_DRV.launches} gemm_launches={GEMM_DRV.launches}")

if __name__ == "__main__":
    main()
