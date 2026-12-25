"""Rattle-CUDA Shared-Prefix Multi-Agent KV Runtime Engine (sm_75).

Loads Pure-Rattle-emitted PTX 7.5 (rattle_shared_kv_sm75.ptx) directly via the CUDA Driver API
(nvcuda.dll on Windows, libcuda.so.1 on Linux). Zero C++ runtime, zero nvcc/ptxas dependency at
runtime, and ZERO PyTorch compute ops inside Rattle execution (PyTorch is used strictly for GPU
memory allocation & independent reference verification).
"""
import ctypes
import hashlib
import math
import pathlib
import sys
import numpy as np
import torch


def _load_cuda_driver():
    if sys.platform == "win32":
        cu = ctypes.WinDLL("nvcuda.dll")
    else:
        cu = ctypes.CDLL("libcuda.so.1")
    cu.cuModuleLoadDataEx.argtypes = [
        ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
        ctypes.c_uint, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_void_p),
    ]
    cu.cuModuleLoadDataEx.restype = ctypes.c_int
    cu.cuModuleGetFunction.argtypes = [
        ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p,
    ]
    cu.cuModuleGetFunction.restype = ctypes.c_int
    cu.cuLaunchKernel.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
        ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
        ctypes.c_uint, ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
    ]
    cu.cuLaunchKernel.restype = ctypes.c_int
    cu.cuFuncGetAttribute.argtypes = [
        ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_void_p,
    ]
    cu.cuFuncGetAttribute.restype = ctypes.c_int
    return cu


def _chk(rc: int, ctx: str):
    if rc != 0:
        raise RuntimeError(f"CUDA Driver API error {rc} in {ctx}")


def quantize_q4_0_torch(w_f32: torch.Tensor) -> torch.Tensor:
    """Quantize [N, K] FP32 matrix into GGML Q4_0 packed uint8 tensor [N, (K//32)*18].
    Each 32-weight block is: [2B fp16 scale d, 16B packed nibbles: low=elem 0..15, high=elem 16..31].
    """
    assert w_f32.ndim == 2 and w_f32.shape[1] % 32 == 0
    N, K = w_f32.shape
    nb = K // 32
    w = w_f32.detach().float().cpu().reshape(N, nb, 32)
    amax = w.abs().amax(dim=-1)  # [N, nb]
    d = (amax / 7.0).to(torch.float16)  # [N, nb]
    d_f32 = d.float().unsqueeze(-1)
    inv_d = torch.where(d_f32 > 0, 1.0 / d_f32, torch.zeros_like(d_f32))
    q = torch.clamp(torch.round(w * inv_d) + 8.0, 0.0, 15.0).to(torch.uint8)  # [N, nb, 32]
    lo = q[:, :, :16]
    hi = q[:, :, 16:]
    packed = lo | (hi << 4)  # [N, nb, 16] uint8
    d_bytes = d.numpy().view(np.uint8).reshape(N, nb, 2)
    out = np.concatenate([d_bytes, packed.numpy()], axis=-1).reshape(N, nb * 18)
    return torch.from_numpy(out.copy())


def dequantize_q4_0_torch(w_q4: torch.Tensor, K: int) -> torch.Tensor:
    """Exact reference dequantization of GGML Q4_0 [N, (K//32)*18] -> [N, K] FP32."""
    N = w_q4.shape[0]
    nb = K // 32
    arr = w_q4.detach().cpu().numpy().reshape(N, nb, 18)
    d = arr[:, :, :2].copy().view(np.float16).astype(np.float32)  # [N, nb, 1]
    p = arr[:, :, 2:]  # [N, nb, 16]
    lo = (p & 0x0F).astype(np.int32) - 8
    hi = ((p >> 4) & 0x0F).astype(np.int32) - 8
    q = np.concatenate([lo, hi], axis=-1).astype(np.float32)  # [N, nb, 32]
    return torch.from_numpy((q * d).reshape(N, K))


class RattleSharedKvEngine:
    """Zero-PyTorch-compute Rattle sm_75 CUDA backend with blood.cpp shared-prefix KV reuse."""

    KERNELS = [
        "rgpu_shared_prefix_tc_f16_d128_m64",
        "rgpu_shared_prefix_tc_f16_d64_m64",
        "rgpu_shared_prefix_attn_f16_d128_m32",
        "rgpu_shared_prefix_attn_f16_d64_m32",
        "rgpu_private_tail_attn_f16_d128",
        "rgpu_private_tail_attn_f16_d64",
        "rgpu_naive_per_agent_attn_f16_d128",
        "rgpu_naive_per_agent_attn_f16_d64",
        "rgpu_attn_splitk_merge",
        "rgpu_kv_append_f16",
        "rgpu_rope_neox_multi_agent",
        "rgpu_rmsnorm_f32",
        "rgpu_swiglu_f32",
        "rgpu_add_inplace_f32",
        "rgpu_gemm_q4_0_tc_b16",
        "rgpu_gemm_f16w_tc_b16",
        "rgpu_gemm_f16w_b1",
        "rgpu_gemm_q4_0_b1",
    ]

    def __init__(self, ptx_path: str | pathlib.Path | None = None):
        torch.cuda.init()
        _ = torch.empty(1, device="cuda")
        self.cu = _load_cuda_driver()
        if ptx_path is None:
            ptx_path = pathlib.Path(__file__).resolve().parent.parent / "ptx" / "rattle_shared_kv_sm75.ptx"
        self.ptx_path = pathlib.Path(ptx_path)
        raw = self.ptx_path.read_bytes()
        self.ptx_bytes = len(raw)
        self.ptx_sha256 = hashlib.sha256(raw).hexdigest()

        ptx_z = raw + b"\x00"
        err_buf = ctypes.create_string_buffer(65536)
        opts = (ctypes.c_int * 2)(5, 6)
        vals = (ctypes.c_void_p * 2)(ctypes.cast(err_buf, ctypes.c_void_p), ctypes.c_void_p(65536))
        self.mod = ctypes.c_void_p()
        rc = self.cu.cuModuleLoadDataEx(
            ctypes.byref(self.mod),
            ctypes.cast(ctypes.create_string_buffer(ptx_z), ctypes.c_void_p),
            2, opts, vals,
        )
        if rc != 0:
            raise RuntimeError(f"PTX JIT failed rc={rc}: {err_buf.value.decode('utf-8', 'replace')}")

        self.fn = {}
        self.kernel_stats = {}
        for nm in self.KERNELS:
            f = ctypes.c_void_p()
            _chk(self.cu.cuModuleGetFunction(ctypes.byref(f), self.mod, nm.encode()), f"getfn {nm}")
            self.fn[nm] = f
            regs, smem, loc = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
            self.cu.cuFuncGetAttribute(ctypes.byref(regs), 4, f)
            self.cu.cuFuncGetAttribute(ctypes.byref(smem), 1, f)
            self.cu.cuFuncGetAttribute(ctypes.byref(loc), 3, f)
            self.kernel_stats[nm] = {"regs": regs.value, "smem_bytes": smem.value, "local_bytes": loc.value}

        self.launch_counts = {k: 0 for k in self.KERNELS}
        self.pytorch_compute_ops = 0  # MUST stay 0 during Rattle execution!

    def _launch(self, name: str, grid, block, args, stream_ptr: int = 0):
        arr = (ctypes.c_void_p * len(args))(*[ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in args])
        rc = self.cu.cuLaunchKernel(
            self.fn[name],
            grid[0], grid[1], grid[2],
            block[0], block[1], block[2],
            0, ctypes.c_void_p(stream_ptr), arr, None,
        )
        _chk(rc, f"launch {name}")
        self.launch_counts[name] += 1

    def shared_prefix_attention(
        self,
        Q: torch.Tensor,         # [B, H_q, D] fp32
        K_pref: torch.Tensor,    # [H_kv, P_cap, D] fp16 (SHARED across all B agents!)
        V_pref: torch.Tensor,    # [H_kv, P_cap, D] fp16
        K_tail: torch.Tensor,    # [B, H_kv, T_cap, D] fp16 (PRIVATE per agent!)
        V_tail: torch.Tensor,    # [B, H_kv, T_cap, D] fp16
        tail_lens: torch.Tensor, # [B] int32/uint32 on GPU
        prefix_len: int,
        out: torch.Tensor,       # [B, H_q, D] fp32
        part_o: torch.Tensor,    # [max_parts, B, H_q, D] fp32 scratch
        part_m: torch.Tensor,    # [max_parts, B, H_q] fp32 scratch
        part_z: torch.Tensor,    # [max_parts, B, H_q] fp32 scratch
        chunk_sz: int = 256,
        force_m_cta: int | None = None,
        use_tc: bool = True,
    ):
        B, H_q, D = Q.shape
        H_kv, P_cap, _ = K_pref.shape
        _, _, T_cap, _ = K_tail.shape
        R = H_q // H_kv
        scale = 1.0 / math.sqrt(D)
        n_prefix_parts = (prefix_len + chunk_sz - 1) // chunk_sz if prefix_len > 0 else 0
        n_parts = n_prefix_parts + 1
        stream = torch.cuda.current_stream().cuda_stream

        # 1. Joint-Agent Shared-Prefix Attention (reads K_pref, V_pref ONCE across B*R query rows!)
        if n_prefix_parts > 0:
            M = B * R
            if use_tc and force_m_cta is None:
                m_cta = 64
                kname = f"rgpu_shared_prefix_tc_f16_d{D}_m64"
                n_row_tiles = (M + m_cta - 1) // m_cta
                block_th = 128
            else:
                m_cta = 32
                kname = f"rgpu_shared_prefix_attn_f16_d{D}_m32"
                n_row_tiles = (M + m_cta - 1) // m_cta
                block_th = 256
            self._launch(
                kname,
                (n_prefix_parts, H_kv, n_row_tiles),
                (block_th, 1, 1),
                [
                    ctypes.c_uint64(Q.data_ptr()),
                    ctypes.c_uint64(K_pref.data_ptr()),
                    ctypes.c_uint64(V_pref.data_ptr()),
                    ctypes.c_uint64(part_o.data_ptr()),
                    ctypes.c_uint64(part_m.data_ptr()),
                    ctypes.c_uint64(part_z.data_ptr()),
                    ctypes.c_uint32(B), ctypes.c_uint32(H_q), ctypes.c_uint32(H_kv), ctypes.c_uint32(R),
                    ctypes.c_uint32(prefix_len), ctypes.c_uint32(P_cap), ctypes.c_uint32(chunk_sz),
                    ctypes.c_float(scale),
                ],
                stream,
            )

        # 2. Private Per-Agent Tail Attention (writes partition n_prefix_parts)
        tname = f"rgpu_private_tail_attn_f16_d{D}"
        self._launch(
            tname,
            (H_kv, B, 1),
            (128, 1, 1),
            [
                ctypes.c_uint64(Q.data_ptr()),
                ctypes.c_uint64(K_tail.data_ptr()),
                ctypes.c_uint64(V_tail.data_ptr()),
                ctypes.c_uint64(tail_lens.data_ptr()),
                ctypes.c_uint64(part_o.data_ptr()),
                ctypes.c_uint64(part_m.data_ptr()),
                ctypes.c_uint64(part_z.data_ptr()),
                ctypes.c_uint32(B), ctypes.c_uint32(H_q), ctypes.c_uint32(H_kv), ctypes.c_uint32(R),
                ctypes.c_uint32(T_cap), ctypes.c_uint32(n_prefix_parts),
                ctypes.c_float(scale),
            ],
            stream,
        )

        # 3. Online-Softmax Split-K Merge across all n_parts
        self._launch(
            "rgpu_attn_splitk_merge",
            (B * H_q, 1, 1),
            (D, 1, 1),
            [
                ctypes.c_uint64(part_o.data_ptr()),
                ctypes.c_uint64(part_m.data_ptr()),
                ctypes.c_uint64(part_z.data_ptr()),
                ctypes.c_uint64(out.data_ptr()),
                ctypes.c_uint32(B * H_q), ctypes.c_uint32(D), ctypes.c_uint32(n_parts),
            ],
            stream,
        )

    def naive_per_agent_attention(
        self,
        Q: torch.Tensor,         # [B, H_q, D] fp32
        K_full: torch.Tensor,    # [B, H_kv, S_cap, D] fp16 (INDEPENDENT per-agent copy!)
        V_full: torch.Tensor,    # [B, H_kv, S_cap, D] fp16
        seq_lens: torch.Tensor,  # [B] int32 on GPU
        max_seq_len: int,
        out: torch.Tensor,
        part_o: torch.Tensor,
        part_m: torch.Tensor,
        part_z: torch.Tensor,
        chunk_sz: int = 256,
    ):
        B, H_q, D = Q.shape
        _, H_kv, S_cap, _ = K_full.shape
        R = H_q // H_kv
        scale = 1.0 / math.sqrt(D)
        n_chunks = max(1, (max_seq_len + chunk_sz - 1) // chunk_sz)
        stream = torch.cuda.current_stream().cuda_stream
        kname = f"rgpu_naive_per_agent_attn_f16_d{D}"
        self._launch(
            kname,
            (n_chunks, H_kv, B),
            (128, 1, 1),
            [
                ctypes.c_uint64(Q.data_ptr()),
                ctypes.c_uint64(K_full.data_ptr()),
                ctypes.c_uint64(V_full.data_ptr()),
                ctypes.c_uint64(seq_lens.data_ptr()),
                ctypes.c_uint64(part_o.data_ptr()),
                ctypes.c_uint64(part_m.data_ptr()),
                ctypes.c_uint64(part_z.data_ptr()),
                ctypes.c_uint32(B), ctypes.c_uint32(H_q), ctypes.c_uint32(H_kv), ctypes.c_uint32(R),
                ctypes.c_uint32(S_cap), ctypes.c_uint32(chunk_sz),
                ctypes.c_float(scale),
            ],
            stream,
        )
        self._launch(
            "rgpu_attn_splitk_merge",
            (B * H_q, 1, 1),
            (D, 1, 1),
            [
                ctypes.c_uint64(part_o.data_ptr()),
                ctypes.c_uint64(part_m.data_ptr()),
                ctypes.c_uint64(part_z.data_ptr()),
                ctypes.c_uint64(out.data_ptr()),
                ctypes.c_uint32(B * H_q), ctypes.c_uint32(D), ctypes.c_uint32(n_chunks),
            ],
            stream,
        )

    def kv_append_f16(self, K_new, V_new, K_dst, V_dst, pos_arr):
        B, H_kv, D = K_new.shape
        T_cap = K_dst.shape[2]
        stream = torch.cuda.current_stream().cuda_stream
        self._launch(
            "rgpu_kv_append_f16",
            (H_kv, B, 1),
            (D, 1, 1),
            [
                ctypes.c_uint64(K_new.data_ptr()),
                ctypes.c_uint64(V_new.data_ptr()),
                ctypes.c_uint64(K_dst.data_ptr()),
                ctypes.c_uint64(V_dst.data_ptr()),
                ctypes.c_uint64(pos_arr.data_ptr()),
                ctypes.c_uint32(B), ctypes.c_uint32(H_kv), ctypes.c_uint32(T_cap), ctypes.c_uint32(D),
            ],
            stream,
        )

    def rope_neox(self, X, cos_tbl, sin_tbl, pos_arr):
        B, H, D = X.shape
        max_pos = cos_tbl.shape[0]
        stream = torch.cuda.current_stream().cuda_stream
        self._launch(
            "rgpu_rope_neox_multi_agent",
            (H, B, 1),
            (D // 2, 1, 1),
            [
                ctypes.c_uint64(X.data_ptr()),
                ctypes.c_uint64(cos_tbl.data_ptr()),
                ctypes.c_uint64(sin_tbl.data_ptr()),
                ctypes.c_uint64(pos_arr.data_ptr()),
                ctypes.c_uint32(B), ctypes.c_uint32(H), ctypes.c_uint32(D), ctypes.c_uint32(max_pos),
            ],
            stream,
        )

    def rmsnorm(self, X, W, Y, eps: float):
        B, D = X.shape
        stream = torch.cuda.current_stream().cuda_stream
        self._launch(
            "rgpu_rmsnorm_f32",
            (B, 1, 1),
            (256, 1, 1),
            [
                ctypes.c_uint64(X.data_ptr()),
                ctypes.c_uint64(W.data_ptr()),
                ctypes.c_uint64(Y.data_ptr()),
                ctypes.c_uint32(B), ctypes.c_uint32(D), ctypes.c_float(eps),
            ],
            stream,
        )

    def swiglu(self, gate, up, out):
        N = gate.numel()
        stream = torch.cuda.current_stream().cuda_stream
        self._launch(
            "rgpu_swiglu_f32",
            ((N + 255) // 256, 1, 1),
            (256, 1, 1),
            [
                ctypes.c_uint64(gate.data_ptr()),
                ctypes.c_uint64(up.data_ptr()),
                ctypes.c_uint64(out.data_ptr()),
                ctypes.c_uint32(N),
            ],
            stream,
        )

    def add_inplace(self, Y, X):
        N = Y.numel()
        stream = torch.cuda.current_stream().cuda_stream
        self._launch(
            "rgpu_add_inplace_f32",
            ((N + 255) // 256, 1, 1),
            (256, 1, 1),
            [
                ctypes.c_uint64(Y.data_ptr()),
                ctypes.c_uint64(X.data_ptr()),
                ctypes.c_uint32(N),
            ],
            stream,
        )

    def gemm_f16w(self, X, W_f16, Y, use_tc: bool = True):
        B, K = X.shape
        N = W_f16.shape[0]
        stream = torch.cuda.current_stream().cuda_stream
        if use_tc and B > 1 and B <= 16 and K % 32 == 0:
            self._launch(
                "rgpu_gemm_f16w_tc_b16",
                ((N + 31) // 32, 1, 1),
                (128, 1, 1),
                [
                    ctypes.c_uint64(X.data_ptr()),
                    ctypes.c_uint64(W_f16.data_ptr()),
                    ctypes.c_uint64(Y.data_ptr()),
                    ctypes.c_uint32(B), ctypes.c_uint32(N), ctypes.c_uint32(K),
                ],
                stream,
            )
            return
        assert B == 1, f"Scalar f16w fallback only for B=1 (got B={B})"
        self._launch(
            "rgpu_gemm_f16w_b1",
            ((N + 3) // 4, 1, 1),
            (128, 1, 1),
            [
                ctypes.c_uint64(X.data_ptr()),
                ctypes.c_uint64(W_f16.data_ptr()),
                ctypes.c_uint64(Y.data_ptr()),
                ctypes.c_uint32(N), ctypes.c_uint32(K),
            ],
            stream,
        )

    def gemm_q4_0(self, X, W_q4, Y, use_tc: bool = True):
        B, K = X.shape
        N = W_q4.shape[0]
        stream = torch.cuda.current_stream().cuda_stream
        if use_tc and B > 1 and B <= 16 and K % 32 == 0:
            self._launch(
                "rgpu_gemm_q4_0_tc_b16",
                ((N + 31) // 32, 1, 1),
                (128, 1, 1),
                [
                    ctypes.c_uint64(X.data_ptr()),
                    ctypes.c_uint64(W_q4.data_ptr()),
                    ctypes.c_uint64(Y.data_ptr()),
                    ctypes.c_uint32(B), ctypes.c_uint32(N), ctypes.c_uint32(K),
                ],
                stream,
            )
            return
        assert B == 1, f"Scalar q4_0 fallback only for B=1 (got B={B})"
        self._launch(
            "rgpu_gemm_q4_0_b1",
            ((N + 3) // 4, 1, 1),
            (128, 1, 1),
            [
                ctypes.c_uint64(X.data_ptr()),
                ctypes.c_uint64(W_q4.data_ptr()),
                ctypes.c_uint64(Y.data_ptr()),
                ctypes.c_uint32(N), ctypes.c_uint32(K),
            ],
            stream,
        )
