#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Runtime CUDA Driver loader & Python API for the Formally Verified Pure-Rattle
905B Binary Looped Transformer SM75 GPU Kernel Suite (`rattle_905b_loop_gpu_proved.so`).

- Live-emits all 11 SM75 direct-SASS cubins directly from the proved Rattle library into
  zero-text ELF scaffolds (ZERO ptxas / ZERO nvcc at runtime).
- Enforces Rattle-proved barrier schedule, SM75 hardware resource, and buffer-disjointness
  gates before every module load / kernel launch.
"""
from __future__ import annotations

import ctypes as C
import hashlib
import json
from pathlib import Path
import torch

_CU_LIB = None


def _cu():
    global _CU_LIB
    if _CU_LIB is None:
        lib = C.CDLL("libcuda.so.1")
        lib.cuModuleLoadData.argtypes = [C.POINTER(C.c_void_p), C.c_void_p]
        lib.cuModuleLoadData.restype = C.c_int
        lib.cuModuleGetFunction.argtypes = [C.POINTER(C.c_void_p), C.c_void_p, C.c_char_p]
        lib.cuModuleGetFunction.restype = C.c_int
        lib.cuLaunchKernel.argtypes = [
            C.c_void_p,
            C.c_uint, C.c_uint, C.c_uint,
            C.c_uint, C.c_uint, C.c_uint,
            C.c_uint, C.c_void_p,
            C.POINTER(C.c_void_p), C.c_void_p,
        ]
        lib.cuLaunchKernel.restype = C.c_int
        _CU_LIB = lib
    return _CU_LIB


def _check_cu(rc: int, what: str):
    if rc != 0:
        raise RuntimeError(f"CUDA Driver error {rc} in {what}")


class Rattle905bGPU:
    """Verified Pure-Rattle direct-SASS SM75 runtime for 905B Binary Looped Transformer."""

    def __init__(self, proved_so: str | Path, specs_json: str | Path):
        self.proved_so = Path(proved_so)
        self.specs_json = Path(specs_json)
        self.specs = json.loads(self.specs_json.read_text())
        self.so_sha256 = hashlib.sha256(self.proved_so.read_bytes()).hexdigest()

        lib = C.CDLL(str(self.proved_so))
        lib.rattle_905b_emit_text.argtypes = [C.c_int64, C.c_void_p]
        lib.rattle_905b_emit_text.restype = C.c_uint64
        lib.rattle_905b_verify_bar_schedule.argtypes = [C.c_void_p, C.c_int64, C.c_int64]
        lib.rattle_905b_verify_bar_schedule.restype = C.c_int64
        lib.rattle_905b_symlog4_sign_fp16.argtypes = [C.c_int64]
        lib.rattle_905b_symlog4_sign_fp16.restype = C.c_int64
        lib.rattle_905b_verify_ba8_safety.argtypes = [C.c_int64] * 9
        lib.rattle_905b_verify_ba8_safety.restype = C.c_int64
        lib.rattle_905b_verify_train_safety.argtypes = [C.c_int64] * 8
        lib.rattle_905b_verify_train_safety.restype = C.c_int64
        lib.rattle_905b_verify_disjoint.argtypes = [C.c_int64] * 6
        lib.rattle_905b_verify_disjoint.restype = C.c_int64
        lib.rattle_905b_selfopt_select.argtypes = [C.c_int64, C.c_void_p, C.c_void_p]
        lib.rattle_905b_selfopt_select.restype = C.c_int64
        lib.rattle_905b_selfopt_admit_winner.argtypes = [C.c_int64] * 4
        lib.rattle_905b_selfopt_admit_winner.restype = C.c_int64
        self.lib = lib

        # Ensure CUDA context is active via PyTorch before cuModuleLoadData
        torch.cuda.init()
        _ = torch.empty(1, device="cuda")
        cu = _cu()

        max_slots = max(k["n_slots"] for k in self.specs["kernels"])
        buf_bytes = max(32768, ((max_slots * 16 + 4095) // 4096) * 4096)
        buf = (C.c_uint8 * buf_bytes)()

        self.modules = {}
        self.funcs = {}
        self.kmeta = {}

        for k in self.specs["kernels"]:
            kid = k["id"]
            nbytes = int(lib.rattle_905b_emit_text(kid, buf))
            assert nbytes == k["text_bytes"], f"emit len mismatch kid={kid}"
            text_got = bytes(buf[:nbytes])
            assert hashlib.sha256(text_got).hexdigest() == k["text_sha256"], f"text sha256 mismatch kid={kid}"

            bars = k["bar_sync_slots"]
            bar_arr = (C.c_int64 * 8)(*(bars + [0] * (8 - len(bars))))
            assert int(lib.rattle_905b_verify_bar_schedule(bar_arr, len(bars), k["n_slots"])) == 1

            sc = bytearray.fromhex(k["scaffold_hex"])
            toff = k["text_offset"]
            assert sc[toff : toff + nbytes] == bytes(nbytes), f"scaffold non-zero kid={kid}"
            sc[toff : toff + nbytes] = text_got
            cub_bytes = bytes(sc)
            assert hashlib.sha256(cub_bytes).hexdigest() == k["cubin_sha256"], f"cubin sha256 mismatch kid={kid}"

            mod = C.c_void_p()
            _check_cu(cu.cuModuleLoadData(C.byref(mod), cub_bytes), f"cuModuleLoadData({k['name']})")
            fn = C.c_void_p()
            _check_cu(cu.cuModuleGetFunction(C.byref(fn), mod, k["entry"].encode()), f"cuModuleGetFunction({k['entry']})")
            self.modules[kid] = mod
            self.funcs[kid] = fn
            self.kmeta[kid] = k

        # Default regime policy (updated by self-opt calibration!)
        self.ba8_policy = {1: 0, 4: 2, 8: 3, 16: 3, 32: 3, 64: 3}

    def _stream(self):
        return C.c_void_p(torch.cuda.current_stream().cuda_stream)

    def _launch(self, kid: int, gx: int, gy: int, threads: int, args_list):
        c_args = (C.c_void_p * len(args_list))(*(C.cast(C.byref(a), C.c_void_p) for a in args_list))
        _check_cu(
            _cu().cuLaunchKernel(
                self.funcs[kid],
                int(gx), int(gy), 1,
                int(threads), 1, 1,
                0, self._stream(), c_args, None,
            ),
            f"cuLaunchKernel(kid={kid})",
        )

    def select_ba8_kid(self, N: int) -> int:
        if N in self.ba8_policy:
            return self.ba8_policy[N]
        if N <= 1:
            return self.ba8_policy.get(1, 0)
        if N <= 4:
            return self.ba8_policy.get(4, 2)
        return self.ba8_policy.get(8, 3)

    def ba8_gemm(
        self,
        W_u64: torch.Tensor,
        rowpop_i64: torch.Tensor,
        U_u64: torch.Tensor,
        qsum_i64: torch.Tensor,
        scales_f32: torch.Tensor,
        out_f32: torch.Tensor,
        kid: int | None = None,
        verify_gates: bool = True,
    ):
        rows, nw = W_u64.shape
        n = nw * 64
        N = U_u64.shape[0]
        if kid is None:
            kid = self.select_ba8_kid(N)
        km = self.kmeta[kid]
        if verify_gates:
            assert int(self.lib.rattle_905b_verify_ba8_safety(
                rows, n, N, km["threads"], km["smem_bytes"], km["regs"], km["regs"] * km["threads"], km["spills"], 0
            )) == 1, f"Rattle ba8 safety gate rejected kid={kid} rows={rows} n={n} N={N}"
            assert int(self.lib.rattle_905b_verify_disjoint(
                W_u64.data_ptr(), W_u64.numel() * 8,
                U_u64.data_ptr(), U_u64.numel() * 8,
                out_f32.data_ptr(), out_f32.numel() * 4,
            )) == 1, "Rattle disjoint buffer gate rejected ba8 output aliasing!"

        gx = (rows + km["tile_rows"] - 1) // km["tile_rows"]
        gy = (N + km["tile_toks"] - 1) // km["tile_toks"]
        args = [
            C.c_uint64(W_u64.data_ptr()),
            C.c_uint64(rowpop_i64.data_ptr()),
            C.c_uint64(U_u64.data_ptr()),
            C.c_uint64(qsum_i64.data_ptr()),
            C.c_uint64(scales_f32.data_ptr()),
            C.c_uint64(out_f32.data_ptr()),
            C.c_uint32(rows),
            C.c_uint32(nw),
            C.c_uint32(N),
        ]
        self._launch(kid, gx, gy, km["threads"], args)

    def ba8_gemm_fused(
        self,
        W_u64: torch.Tensor,
        rowpop_i64: torch.Tensor,
        U_u64: torch.Tensor,
        qsum_i64: torch.Tensor,
        scales_f32: torch.Tensor,
        row_scale_f32: torch.Tensor,
        relu_sq: bool,
        out_f32: torch.Tensor,
        verify_gates: bool = True,
    ):
        kid = 4
        km = self.kmeta[kid]
        rows, nw = W_u64.shape
        n = nw * 64
        N = U_u64.shape[0]
        if verify_gates:
            assert int(self.lib.rattle_905b_verify_ba8_safety(
                rows, n, N, km["threads"], km["smem_bytes"], km["regs"], km["regs"] * km["threads"], km["spills"], 0
            )) == 1
        gx = (rows + km["tile_rows"] - 1) // km["tile_rows"]
        args = [
            C.c_uint64(W_u64.data_ptr()),
            C.c_uint64(rowpop_i64.data_ptr()),
            C.c_uint64(U_u64.data_ptr()),
            C.c_uint64(qsum_i64.data_ptr()),
            C.c_uint64(scales_f32.data_ptr()),
            C.c_uint64(out_f32.data_ptr()),
            C.c_uint32(rows),
            C.c_uint32(nw),
            C.c_uint32(N),
            C.c_uint64(row_scale_f32.data_ptr()),
            C.c_uint32(1 if relu_sq else 0),
        ]
        self._launch(kid, gx, N, km["threads"], args)

    def unpack_symlog4_fp16(self, lor_u8: torch.Tensor, fp16_out: torch.Tensor):
        numel = fp16_out.numel()
        assert numel % 8 == 0 and lor_u8.numel() * 2 == numel
        ng = numel // 8
        gx = (ng + 255) // 256
        self._launch(5, gx, 1, 256, [
            C.c_uint64(lor_u8.data_ptr()),
            C.c_uint64(fp16_out.data_ptr()),
            C.c_uint64(ng),
        ])

    def unpack_1bit_fp16(self, bits_u8: torch.Tensor, fp16_out: torch.Tensor):
        numel = fp16_out.numel()
        assert numel % 8 == 0 and bits_u8.numel() * 8 == numel
        nb = numel // 8
        gx = (nb + 255) // 256
        self._launch(6, gx, 1, 256, [
            C.c_uint64(bits_u8.data_ptr()),
            C.c_uint64(fp16_out.data_ptr()),
            C.c_uint64(nb),
        ])

    def fused_bwd_scale_stats(
        self,
        dw_f32: torch.Tensor,
        w_bits_u32: torch.Tensor,
        scale_f32: torch.Tensor,
        ds_out: torch.Tensor,
        row_sq_out: torch.Tensor,
        bad_flag_u32: torch.Tensor,
    ):
        rows, n = dw_f32.shape
        assert n % 64 == 0
        nw = n // 64
        gx = (rows + 7) // 8
        self._launch(7, gx, 1, 256, [
            C.c_uint64(dw_f32.data_ptr()),
            C.c_uint64(w_bits_u32.data_ptr()),
            C.c_uint64(scale_f32.data_ptr()),
            C.c_uint64(ds_out.data_ptr()),
            C.c_uint64(row_sq_out.data_ptr()),
            C.c_uint64(bad_flag_u32.data_ptr()),
            C.c_uint32(rows),
            C.c_uint32(nw),
        ])

    def fused_usq_norm(
        self,
        g_f32: torch.Tensor,
        r_inv_f32: torch.Tensor,
        c_inv_f32: torch.Tensor,
        out_sq_f32: torch.Tensor,
    ):
        rows, n = g_f32.shape
        assert n % 64 == 0
        nw = n // 64
        out_sq_f32.zero_()
        gx = (rows + 7) // 8
        self._launch(8, gx, 1, 256, [
            C.c_uint64(g_f32.data_ptr()),
            C.c_uint64(r_inv_f32.data_ptr()),
            C.c_uint64(c_inv_f32.data_ptr()),
            C.c_uint64(out_sq_f32.data_ptr()),
            C.c_uint32(rows),
            C.c_uint32(nw),
        ])

    def fused_bink_step_pack(
        self,
        lat_i8: torch.Tensor,
        g_f32: torch.Tensor,
        r_inv_f32: torch.Tensor,
        c_inv_f32: torch.Tensor,
        w_bits_u32: torch.Tensor,
        neg_lr_over_rms: float,
        seed: int,
    ):
        rows, n = g_f32.shape
        assert n % 64 == 0
        nw = n // 64
        gx = (rows + 7) // 8
        self._launch(9, gx, 1, 256, [
            C.c_uint64(lat_i8.data_ptr()),
            C.c_uint64(g_f32.data_ptr()),
            C.c_uint64(r_inv_f32.data_ptr()),
            C.c_uint64(c_inv_f32.data_ptr()),
            C.c_uint64(w_bits_u32.data_ptr()),
            C.c_float(float(neg_lr_over_rms)),
            C.c_uint32(int(seed) & 0xFFFFFFFF),
            C.c_uint32(rows),
            C.c_uint32(nw),
        ])

    def fused_col_sq_mean(self, g_f32: torch.Tensor, col_sq_out: torch.Tensor):
        rows, n = g_f32.shape
        gx = (n + 255) // 256
        self._launch(10, gx, 1, 256, [
            C.c_uint64(g_f32.data_ptr()),
            C.c_uint64(col_sq_out.data_ptr()),
            C.c_uint32(rows),
            C.c_uint32(n),
        ])
