#!/usr/bin/env python3
"""Hot-swappable PyTorch CUDA Driver + Autograd Ops for Rattle SM87 v3 Kernels (14 kernels)."""
import ctypes, hashlib, sys
from pathlib import Path
from typing import Dict, Optional
import torch
import torch.nn.functional as F

V2_DIR = Path("/mnt/jetson-ssd/agillm3-700m-looped-pretrain/rattle_ptx_v2")
if str(V2_DIR) not in sys.path:
    sys.path.insert(0, str(V2_DIR))
from rattle_sm87_v2_driver import (  # noqa: E402
    RattleDBlockLatentMixFn,
    RattleGatedResidualV2Fn,
    RattleLoopMixV2Fn,
)

_CUresult = ctypes.c_int
_CUmodule = ctypes.c_void_p
_CUfunction = ctypes.c_void_p
_CUstream = ctypes.c_void_p

V3_KERNELS = [
    "rattle_sm87_dblock_latent_mix_v4_bf16",
    "rattle_sm87_dblock_latent_mix_v4_f32",
    "rattle_sm87_dblock_bwd_v4_bf16",
    "rattle_sm87_gated_residual_v4_bf16",
    "rattle_sm87_gated_residual_v4_f32",
    "rattle_sm87_fused_loop_mix_bias_v4_bf16",
    "rattle_sm87_fused_loop_mix_bias_v4_f32",
    "rattle_sm87_euler_lerp_v4_f32",
    "rattle_sm87_bf16_g2_row_mean_v4",
    "rattle_sm87_bf16_g2_col_mean_v4",
    "rattle_sm87_factored_adamw_v4_bf16",
    "rattle_sm87_adamw_1d_v4_bf16",
    "rattle_sm87_adamw_1d_v4_f32",
    "rattle_sm87_fused_ce_fwd_bwd_bf16",
    "rattle_sm87_muon_momentum_norm_v4",
    "rattle_sm87_muon_update_rms_v4_bf16",
    "rattle_sm87_qk_clip_head_v4_bf16",
]


class RattleSM87V3Driver:
    def __init__(self, cubin_path: Optional[str] = None):
        if cubin_path is None:
            cubin_path = str(Path(__file__).resolve().parent / "rattle_sm87_v3_train.sm87.cubin")
        torch.cuda.init()
        _ = torch.empty(1, device="cuda")

        self.libcuda = ctypes.CDLL("libcuda.so.1")
        self.libcuda.cuModuleLoadData.argtypes = [ctypes.POINTER(_CUmodule), ctypes.c_void_p]
        self.libcuda.cuModuleLoadData.restype = _CUresult
        self.libcuda.cuModuleUnload.argtypes = [_CUmodule]
        self.libcuda.cuModuleUnload.restype = _CUresult
        self.libcuda.cuModuleGetFunction.argtypes = [ctypes.POINTER(_CUfunction), _CUmodule, ctypes.c_char_p]
        self.libcuda.cuModuleGetFunction.restype = _CUresult
        self.libcuda.cuLaunchKernel.argtypes = [
            _CUfunction, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, _CUstream, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
        ]
        self.libcuda.cuLaunchKernel.restype = _CUresult

        self.mod: Optional[_CUmodule] = None
        self._buf = None
        self.fns: Dict[str, _CUfunction] = {}
        self.cubin_path = Path(cubin_path)
        self.cubin_sha256 = ""
        self.hotload_generation = 0
        self.launch_count = 0
        self._load_module(self.cubin_path)

    def _load_module(self, path: Path):
        assert path.exists(), f"Missing SM87 v3 CUBIN: {path}"
        data = path.read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        buf = ctypes.create_string_buffer(data, len(data))
        mod = _CUmodule()
        rc = self.libcuda.cuModuleLoadData(ctypes.byref(mod), ctypes.cast(buf, ctypes.c_void_p))
        assert rc == 0, f"cuModuleLoadData failed rc={rc}"
        fns = {}
        for name in V3_KERNELS:
            fn = _CUfunction()
            rc = self.libcuda.cuModuleGetFunction(ctypes.byref(fn), mod, name.encode())
            if rc != 0:
                self.libcuda.cuModuleUnload(mod)
                raise RuntimeError(f"cuModuleGetFunction({name}) failed rc={rc}")
            fns[name] = fn
        old_mod = self.mod
        self.mod, self._buf, self.fns = mod, buf, fns
        self.cubin_path, self.cubin_sha256 = path, sha
        if old_mod is not None:
            torch.cuda.synchronize()
            self.libcuda.cuModuleUnload(old_mod)

    def hot_swap_cubin(self, new_cubin_path: str, expected_sha256: Optional[str] = None) -> dict:
        """Atomically hot-swap active SM87 CUBIN with SHA check + GPU parity smoke test + rollback."""
        new_p = Path(new_cubin_path)
        if not new_p.exists():
            raise FileNotFoundError(f"Hot-swap CUBIN not found: {new_p}")
        data = new_p.read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        if expected_sha256 and sha != expected_sha256:
            raise ValueError(f"CUBIN SHA mismatch: got {sha[:16]}, expected {expected_sha256[:16]}")
        old_mod, old_buf, old_fns = self.mod, self._buf, self.fns
        buf = ctypes.create_string_buffer(data, len(data))
        mod = _CUmodule()
        rc = self.libcuda.cuModuleLoadData(ctypes.byref(mod), ctypes.cast(buf, ctypes.c_void_p))
        if rc != 0:
            raise RuntimeError(f"Hot-swap cuModuleLoadData failed rc={rc}")
        fns = {}
        try:
            for name in V3_KERNELS:
                fn = _CUfunction()
                rc = self.libcuda.cuModuleGetFunction(ctypes.byref(fn), mod, name.encode())
                if rc != 0:
                    raise RuntimeError(f"Hot-swap missing kernel {name} rc={rc}")
                fns[name] = fn
            self.mod, self._buf, self.fns = mod, buf, fns
            self._parity_smoke_test()
        except Exception:
            self.mod, self._buf, self.fns = old_mod, old_buf, old_fns
            self.libcuda.cuModuleUnload(mod)
            raise
        self.cubin_path, self.cubin_sha256 = new_p, sha
        self.hotload_generation += 1
        if old_mod is not None:
            torch.cuda.synchronize()
            self.libcuda.cuModuleUnload(old_mod)
        return {"ok": True, "cubin_path": str(new_p), "cubin_sha256": sha, "generation": self.hotload_generation}

    @torch.no_grad()
    def _parity_smoke_test(self):
        logits = torch.randn(4, 257, device="cuda", dtype=torch.bfloat16)
        tg = torch.tensor([1, 256, 0, -100], device="cuda", dtype=torch.long)
        ref = F.cross_entropy(logits[:3].float(), tg[:3], reduction="sum").item()
        got = self.fused_ce_fwd_bwd_inplace_bf16(logits.clone(), tg, scale=0.0).item()
        assert abs(ref - got) < 0.05, f"Hot-swap CE parity failed: ref={ref} got={got}"
        w = torch.randn(8, 64, device="cuda", dtype=torch.float32)
        m = torch.zeros_like(w)
        p = w.to(torch.bfloat16)
        g = torch.randn_like(p)
        vr = torch.ones(8, device="cuda", dtype=torch.float32)
        vc = torch.ones(64, device="cuda", dtype=torch.float32)
        self.factored_adamw_bf16(w, m, p, g, vr, vc, 0.9, 0.999, 1e-4, 1e-8)
        assert torch.isfinite(w).all() and torch.isfinite(p).all()

    def _launch_grid(self, fn_name: str, grid_x: int, block_x: int, params: list):
        if grid_x <= 0:
            return
        arr = (ctypes.c_void_p * len(params))(*[ctypes.cast(ctypes.byref(p), ctypes.c_void_p) for p in params])
        stream = _CUstream(int(torch.cuda.current_stream().cuda_stream))
        rc = self.libcuda.cuLaunchKernel(self.fns[fn_name], grid_x, 1, 1, block_x, 1, 1, 0, stream, arr, None)
        assert rc == 0, f"cuLaunchKernel({fn_name}) failed rc={rc}"
        self.launch_count += 1

    def _launch(self, fn_name: str, n_vec: int, params: list, block: int = 256):
        if n_vec > 0:
            self._launch_grid(fn_name, (n_vec + block - 1) // block, block, params)

    def dblock_latent_mix(self, h_pre, h_rec, eps, cond, alpha: float, sigma: float):
        d, n = int(cond.numel()), int(h_pre.numel())
        if h_pre.dtype == torch.bfloat16 and n % 8 == 0 and d % 8 == 0:
            hp, hr, ep, cd = h_pre.contiguous(), h_rec.to(torch.bfloat16).contiguous(), eps.to(torch.bfloat16).contiguous(), cond.to(torch.bfloat16).contiguous()
            out = torch.empty_like(hp)
            self._launch("rattle_sm87_dblock_latent_mix_v4_bf16", n // 8, [
                ctypes.c_uint64(out.data_ptr()), ctypes.c_uint64(hp.data_ptr()), ctypes.c_uint64(hr.data_ptr()),
                ctypes.c_uint64(ep.data_ptr()), ctypes.c_uint64(cd.data_ptr()),
                ctypes.c_float(float(alpha)), ctypes.c_float(float(1.0 - alpha)), ctypes.c_float(float(sigma)),
                ctypes.c_uint32(d), ctypes.c_uint32(n),
            ])
            return out
        return ((1.0 - alpha) * h_pre.float() + alpha * h_rec.float() + sigma * eps.float() + cond.float()).to(h_pre.dtype)

    def dblock_bwd_bf16(self, grad_out, alpha: float):
        n = int(grad_out.numel())
        if grad_out.dtype == torch.bfloat16 and n % 8 == 0:
            go = grad_out.contiguous()
            g_pre, g_rec = torch.empty_like(go), torch.empty_like(go)
            self._launch("rattle_sm87_dblock_bwd_v4_bf16", n // 8, [
                ctypes.c_uint64(g_pre.data_ptr()), ctypes.c_uint64(g_rec.data_ptr()), ctypes.c_uint64(go.data_ptr()),
                ctypes.c_float(float(1.0 - alpha)), ctypes.c_float(float(alpha)), ctypes.c_uint32(n),
            ])
            return g_pre, g_rec
        return grad_out * (1.0 - alpha), grad_out * alpha

    def gated_residual(self, h_prev, h_new, gamma: float):
        n = int(h_prev.numel())
        if h_prev.dtype == torch.bfloat16 and n % 8 == 0:
            hp, hn = h_prev.contiguous(), h_new.to(torch.bfloat16).contiguous()
            out = torch.empty_like(hp)
            self._launch("rattle_sm87_gated_residual_v4_bf16", n // 8, [
                ctypes.c_uint64(out.data_ptr()), ctypes.c_uint64(hp.data_ptr()), ctypes.c_uint64(hn.data_ptr()),
                ctypes.c_float(float(gamma)), ctypes.c_uint32(n),
            ])
            return out
        return (h_prev.float() + gamma * (h_new.float() - h_prev.float())).to(h_prev.dtype)

    def fused_loop_mix_bias(self, h_pre, h_rec, cond, beta: float):
        d, n = int(cond.numel()), int(h_pre.numel())
        if h_pre.dtype == torch.bfloat16 and n % 8 == 0 and d % 8 == 0:
            hp, hr, cd = h_pre.contiguous(), h_rec.to(torch.bfloat16).contiguous(), cond.to(torch.bfloat16).contiguous()
            out = torch.empty_like(hp)
            self._launch("rattle_sm87_fused_loop_mix_bias_v4_bf16", n // 8, [
                ctypes.c_uint64(out.data_ptr()), ctypes.c_uint64(hp.data_ptr()), ctypes.c_uint64(hr.data_ptr()),
                ctypes.c_uint64(cd.data_ptr()), ctypes.c_float(float(beta)), ctypes.c_float(float(1.0 - beta)),
                ctypes.c_uint32(d), ctypes.c_uint32(n),
            ])
            return out
        return ((1.0 - beta) * h_pre.float() + beta * h_rec.float() + cond.float()).to(h_pre.dtype)

    def bf16_g2_row_col_ema(self, vr: torch.Tensor, vc: torch.Tensor, grad_bf16: torch.Tensor, b2: float):
        R, C = int(grad_bf16.shape[0]), int(grad_bf16.shape[1])
        g = grad_bf16.contiguous()
        self._launch_grid("rattle_sm87_bf16_g2_row_mean_v4", R, 256, [
            ctypes.c_uint64(vr.data_ptr()), ctypes.c_uint64(g.data_ptr()),
            ctypes.c_float(float(b2)), ctypes.c_float(float((1.0 - b2) / float(C))),
            ctypes.c_uint32(R), ctypes.c_uint32(C),
        ])
        self._launch_grid("rattle_sm87_bf16_g2_col_mean_v4", C // 64, 256, [
            ctypes.c_uint64(vc.data_ptr()), ctypes.c_uint64(g.data_ptr()),
            ctypes.c_float(float(b2)), ctypes.c_float(float((1.0 - b2) / float(R))),
            ctypes.c_uint32(R), ctypes.c_uint32(C),
        ])

    def factored_adamw_bf16(self, master, m, param_bf16, grad_bf16, vr_scaled, vc_scaled,
                            b1: float, wd_mul: float, step_size: float, eps: float):
        R, C = int(master.shape[0]), int(master.shape[1])
        n = R * C
        g = grad_bf16.contiguous()
        self._launch("rattle_sm87_factored_adamw_v4_bf16", n // 4, [
            ctypes.c_uint64(master.data_ptr()), ctypes.c_uint64(m.data_ptr()),
            ctypes.c_uint64(param_bf16.data_ptr()), ctypes.c_uint64(g.data_ptr()),
            ctypes.c_uint64(vr_scaled.data_ptr()), ctypes.c_uint64(vc_scaled.data_ptr()),
            ctypes.c_float(float(b1)), ctypes.c_float(float(1.0 - b1)),
            ctypes.c_float(float(wd_mul)), ctypes.c_float(float(step_size)), ctypes.c_float(float(eps)),
            ctypes.c_uint32(C), ctypes.c_uint32(n),
        ])

    def adamw_1d(self, master, m, v, param, grad, b1: float, b2: float, inv_bc2: float,
                 wd_mul: float, step_size: float, eps: float):
        n = int(master.numel())
        g = grad.contiguous()
        fn = "rattle_sm87_adamw_1d_v4_bf16" if param.dtype == torch.bfloat16 else "rattle_sm87_adamw_1d_v4_f32"
        self._launch(fn, n // 4, [
            ctypes.c_uint64(master.data_ptr()), ctypes.c_uint64(m.data_ptr()), ctypes.c_uint64(v.data_ptr()),
            ctypes.c_uint64(param.data_ptr()), ctypes.c_uint64(g.data_ptr()),
            ctypes.c_float(float(b1)), ctypes.c_float(float(1.0 - b1)),
            ctypes.c_float(float(b2)), ctypes.c_float(float(1.0 - b2)),
            ctypes.c_float(float(inv_bc2)), ctypes.c_float(float(wd_mul)),
            ctypes.c_float(float(step_size)), ctypes.c_float(float(eps)),
            ctypes.c_uint32(n),
        ])

    def fused_ce_fwd_bwd_inplace_bf16(self, logits_bf16: torch.Tensor, targets_i64: torch.Tensor, scale: float) -> torch.Tensor:
        rows, vocab = int(logits_bf16.shape[0]), int(logits_bf16.shape[1])
        losses = torch.empty(rows, device=logits_bf16.device, dtype=torch.float32)
        tg = targets_i64.contiguous()
        self._launch_grid("rattle_sm87_fused_ce_fwd_bwd_bf16", rows, 256, [
            ctypes.c_uint64(logits_bf16.data_ptr()), ctypes.c_uint64(tg.data_ptr()),
            ctypes.c_uint64(losses.data_ptr()),
            ctypes.c_float(float(scale)), ctypes.c_uint32(vocab), ctypes.c_uint32(rows),
        ])
        return losses.sum()



    def _launch_grid_2d(self, fn_name: str, gx: int, gy: int, block: int, params: list):
        if gx <= 0 or gy <= 0:
            return
        arr = (ctypes.c_void_p * len(params))(*[ctypes.cast(ctypes.byref(p), ctypes.c_void_p) for p in params])
        stream = _CUstream(int(torch.cuda.current_stream().cuda_stream))
        rc = self.libcuda.cuLaunchKernel(self.fns[fn_name], gx, gy, 1, block, 1, 1, 0, stream, arr, None)
        assert rc == 0, f"cuLaunchKernel({fn_name}) failed rc={rc}"
        self.launch_count += 1

    def muon_momentum_norm(self, m: torch.Tensor, grad_bf16: torch.Tensor, norm_sq: torch.Tensor,
                           beta: float = 0.95, alpha: float = 1.0):
        n = int(m.numel())
        g = grad_bf16.contiguous()
        norm_sq.zero_()
        self._launch("rattle_sm87_muon_momentum_norm_v4", n // 4, [
            ctypes.c_uint64(m.data_ptr()), ctypes.c_uint64(g.data_ptr()),
            ctypes.c_uint64(norm_sq.data_ptr()),
            ctypes.c_float(float(beta)), ctypes.c_float(float(alpha)), ctypes.c_uint32(n),
        ])

    def muon_update_rms_bf16(self, master: torch.Tensor, param_bf16: torch.Tensor, ortho_bf16: torch.Tensor,
                             wd_mul: float, step_rms: float):
        n = int(master.numel())
        o = ortho_bf16.contiguous()
        self._launch("rattle_sm87_muon_update_rms_v4_bf16", n // 4, [
            ctypes.c_uint64(master.data_ptr()), ctypes.c_uint64(param_bf16.data_ptr()),
            ctypes.c_uint64(o.data_ptr()),
            ctypes.c_float(float(wd_mul)), ctypes.c_float(float(step_rms)), ctypes.c_uint32(n),
        ])

    def qk_clip_head_bf16(self, master: torch.Tensor, param_bf16: torch.Tensor, s_max: torch.Tensor,
                          tau: float = 100.0, n_heads: int = 16):
        n = int(master.numel())
        head_elems = n // n_heads
        gy = ((head_elems // 4) + 255) // 256
        self._launch_grid_2d("rattle_sm87_qk_clip_head_v4_bf16", n_heads, gy, 256, [
            ctypes.c_uint64(master.data_ptr()), ctypes.c_uint64(param_bf16.data_ptr()),
            ctypes.c_uint64(s_max.data_ptr()),
            ctypes.c_float(float(tau)), ctypes.c_uint32(head_elems), ctypes.c_uint32(n_heads),
        ])

    @staticmethod
    def newton_schulz_5(m: torch.Tensor, norm_sq: torch.Tensor) -> torch.Tensor:
        inv_n = torch.rsqrt(norm_sq.clamp_min(1e-14))
        x = (m * inv_n).to(torch.bfloat16)
        trans = x.shape[0] > x.shape[1]
        if trans:
            x = x.t().contiguous()
        for _ in range(5):
            a = x @ x.t()
            b = torch.addmm(a, a, a, beta=-4.775, alpha=2.0315)
            x = torch.addmm(x, b, x, beta=3.4445)
        return x.t().contiguous() if trans else x.contiguous()


class RattleFusedChunkedLinearCEFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor],
                targets: torch.Tensor, chunk_tokens: int, drv: RattleSM87V3Driver):
        N, D = h.shape
        needs_h, needs_w = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        needs_b = (bias is not None) and ctx.needs_input_grad[2]
        needs_any = needs_h or needs_w or needs_b

        d_h = torch.empty_like(h) if needs_h else None
        d_w = torch.zeros_like(weight) if needs_w else None
        d_b = torch.zeros_like(bias) if needs_b else None
        total_loss = h.new_zeros((), dtype=torch.float32)
        scale = (1.0 / float(N)) if needs_any else 0.0
        w_dt = weight.dtype

        for start in range(0, N, chunk_tokens):
            end = min(start + chunk_tokens, N)
            hc = h[start:end].to(w_dt).contiguous()
            tc = targets[start:end]
            logits = F.linear(hc, weight, bias).contiguous()
            total_loss = total_loss + drv.fused_ce_fwd_bwd_inplace_bf16(logits, tc, scale=scale)
            if needs_any:
                if needs_h:
                    d_h[start:end] = torch.matmul(logits, weight).to(h.dtype)
                if needs_w:
                    d_w.addmm_(logits.t(), hc)
                if needs_b:
                    d_b.add_(logits.float().sum(dim=0).to(bias.dtype))
            del logits

        ctx.save_for_backward(
            d_h if d_h is not None else torch.empty(0, device=h.device),
            d_w if d_w is not None else torch.empty(0, device=h.device),
            d_b if d_b is not None else torch.empty(0, device=h.device),
        )
        ctx.flags = (needs_h, needs_w, needs_b)
        return total_loss / float(N)

    @staticmethod
    def backward(ctx, grad_out):
        d_h, d_w, d_b = ctx.saved_tensors
        needs_h, needs_w, needs_b = ctx.flags
        gh = (d_h * grad_out.to(d_h.dtype)) if needs_h else None
        gw = (d_w * grad_out.to(d_w.dtype)) if needs_w else None
        gb = (d_b * grad_out.to(d_b.dtype)) if needs_b else None
        return gh, gw, gb, None, None, None
