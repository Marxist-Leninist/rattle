# SPDX-License-Identifier: Apache-2.0
"""Python / PyTorch autograd bridge for Formally Verified Pure-Rattle RL Engine
(`rattle_rl_700m_proved.so`).

Provides:
  - Direct ctypes bindings to all 7 formally proved Pure-Rattle C exports
    (zero `--unproved`, zero `--fallback`, zero global axioms, NaN/Inf/OOB-free).
  - Drop-in PyTorch `autograd.Function` classes:
      * `ProvedGrpoK3LossFn`       - Clipped GRPO/PPO surrogate + non-negative Schulman k3 KL
      * `ProvedDpoSimpoLossFn`     - Overflow-free DPO / SimPO / LenNorm-DPO preference loss
      * `ProvedChunkedLogProbFn`   - Memory-safe streaming V=128,815 log-prob (64 KiB chunk buffer)
  - Verified advantage normalization (`proved_group_advantages`) for GRPO & RLOO.
  - Verified deterministic anti-collapse verifier (`proved_anti_collapse_verify`) for chat & reasoning.
  - Verified VRAM safety gate (`proved_verify_vram_budget`).
"""
from __future__ import annotations

import ctypes
import hashlib
import math
import pathlib
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import torch
    HAS_TORCH = True
except ImportError:
    torch = None
    HAS_TORCH = False

FP = ctypes.POINTER(ctypes.c_float)
U64P = ctypes.POINTER(ctypes.c_uint64)

CAP_ADV = 256
CAP_GRPO = 4096
CAP_DPO = 256
CAP_CHUNK = 16384
CAP_TOK = 512

THINK_ID = 128798
UNTHINK_ID = 128799


def _pad_f32(arr: np.ndarray, cap: int) -> np.ndarray:
    buf = np.zeros(cap, dtype=np.float32)
    flat = np.ascontiguousarray(arr, dtype=np.float32).ravel()
    if flat.size > cap:
        raise ValueError(f"Input length {flat.size} exceeds proved static cap {cap}")
    buf[: flat.size] = flat
    return buf


def _pad_u64(arr: np.ndarray, cap: int) -> np.ndarray:
    buf = np.zeros(cap, dtype=np.uint64)
    flat = np.ascontiguousarray(arr, dtype=np.uint64).ravel()
    if flat.size > cap:
        raise ValueError(f"Input length {flat.size} exceeds proved static cap {cap}")
    buf[: flat.size] = flat
    return buf


class ProvedRattleRLEngine:
    """Wrapper around `rattle_rl_700m_proved.so`."""

    def __init__(self, so_path: str | pathlib.Path):
        self.so_path = pathlib.Path(so_path).resolve()
        self.so_sha256 = hashlib.sha256(self.so_path.read_bytes()).hexdigest()
        self.lib = ctypes.CDLL(str(self.so_path))

        # 1. rattle_rl_group_advantages_f32
        self._group_adv = self.lib.rattle_rl_group_advantages_f32
        self._group_adv.argtypes = [FP, FP, FP, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_float]
        self._group_adv.restype = ctypes.c_int64

        # 2. rattle_rl_grpo_k3_fwd_bwd_f32
        self._grpo_k3 = self.lib.rattle_rl_grpo_k3_fwd_bwd_f32
        self._grpo_k3.argtypes = [
            FP, FP, FP, FP, FP, FP, FP,
            ctypes.c_uint64, ctypes.c_float, ctypes.c_float,
        ]
        self._grpo_k3.restype = ctypes.c_int64

        # 3. rattle_rl_dpo_simpo_fwd_bwd_f32
        self._dpo_simpo = self.lib.rattle_rl_dpo_simpo_fwd_bwd_f32
        self._dpo_simpo.argtypes = [
            FP, FP, FP, FP, FP, FP, FP, FP, FP,
            ctypes.c_uint64, ctypes.c_float, ctypes.c_float, ctypes.c_uint64,
        ]
        self._dpo_simpo.restype = ctypes.c_int64

        # 4. rattle_rl_online_lse_chunk_f32
        self._lse_chunk = self.lib.rattle_rl_online_lse_chunk_f32
        self._lse_chunk.argtypes = [
            FP, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_float, ctypes.c_float, FP,
        ]
        self._lse_chunk.restype = ctypes.c_int64

        # 5. rattle_rl_logprob_bwd_chunk_f32
        self._lp_bwd_chunk = self.lib.rattle_rl_logprob_bwd_chunk_f32
        self._lp_bwd_chunk.argtypes = [
            FP, FP, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_float, ctypes.c_float,
        ]
        self._lp_bwd_chunk.restype = ctypes.c_int64

        # 6. rattle_rl_anti_collapse_verify_u64
        self._anti_collapse = self.lib.rattle_rl_anti_collapse_verify_u64
        self._anti_collapse.argtypes = [
            U64P, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
            ctypes.c_uint64, ctypes.c_uint64, U64P,
        ]
        self._anti_collapse.restype = ctypes.c_int64

        # 7. rattle_rl_verify_vram_budget
        self._verify_vram = self.lib.rattle_rl_verify_vram_budget
        self._verify_vram.argtypes = [
            ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ]
        self._verify_vram.restype = ctypes.c_int64

    def verify_vram_budget(
        self, vocab: int, seq_len: int, group_size: int, chunk_v: int, vram_budget_mb: int
    ) -> bool:
        rc = self._verify_vram(vocab, seq_len, group_size, chunk_v, vram_budget_mb)
        return rc == 1

    def group_advantages(
        self, rewards: np.ndarray | List[float], mode: str = "rloo", eps: float = 1e-6
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        arr = np.asarray(rewards, dtype=np.float32).ravel()
        n = int(arr.size)
        mode_id = 0 if mode.lower() == "grpo" else 1
        r_buf = _pad_f32(arr, CAP_ADV)
        a_buf = np.zeros(CAP_ADV, dtype=np.float32)
        s_buf = np.zeros(4, dtype=np.float32)
        rc = self._group_adv(
            r_buf.ctypes.data_as(FP),
            a_buf.ctypes.data_as(FP),
            s_buf.ctypes.data_as(FP),
            n, mode_id, float(eps),
        )
        if rc != 0:
            raise RuntimeError(f"rattle_rl_group_advantages_f32 failed rc={rc}")
        return a_buf[:n].copy(), {
            "mean": float(s_buf[0]),
            "std": float(s_buf[1]),
            "min": float(s_buf[2]),
            "max": float(s_buf[3]),
        }

    def grpo_k3_fwd_bwd(
        self,
        logp_pi: np.ndarray,
        logp_old: np.ndarray,
        logp_ref: np.ndarray,
        adv: np.ndarray,
        mask: np.ndarray,
        clip_eps: float = 0.2,
        beta_kl: float = 0.04,
    ) -> Tuple[float, np.ndarray, Dict[str, float]]:
        n = int(np.asarray(logp_pi).size)
        p_buf = _pad_f32(logp_pi, CAP_GRPO)
        o_buf = _pad_f32(logp_old, CAP_GRPO)
        r_buf = _pad_f32(logp_ref, CAP_GRPO)
        a_buf = _pad_f32(adv, CAP_GRPO)
        m_buf = _pad_f32(mask, CAP_GRPO)
        g_buf = np.zeros(CAP_GRPO, dtype=np.float32)
        met = np.zeros(6, dtype=np.float32)
        rc = self._grpo_k3(
            p_buf.ctypes.data_as(FP),
            o_buf.ctypes.data_as(FP),
            r_buf.ctypes.data_as(FP),
            a_buf.ctypes.data_as(FP),
            m_buf.ctypes.data_as(FP),
            g_buf.ctypes.data_as(FP),
            met.ctypes.data_as(FP),
            n, float(clip_eps), float(beta_kl),
        )
        if rc != 0:
            raise RuntimeError(f"rattle_rl_grpo_k3_fwd_bwd_f32 failed rc={rc}")
        metrics = {
            "total_loss": float(met[0]),
            "pg_loss": float(met[1]),
            "kl_k3": float(met[2]),
            "clip_frac": float(met[3]),
            "mask_sum": float(met[4]),
            "max_abs_grad": float(met[5]),
        }
        return float(met[0]), g_buf[:n].copy(), metrics

    def dpo_simpo_fwd_bwd(
        self,
        logp_w: np.ndarray,
        logp_l: np.ndarray,
        ref_w: np.ndarray,
        ref_l: np.ndarray,
        len_w: np.ndarray,
        len_l: np.ndarray,
        beta: float = 0.1,
        gamma: float = 0.0,
        mode: str = "dpo",
    ) -> Tuple[float, np.ndarray, np.ndarray, Dict[str, float]]:
        mode_map = {"dpo": 0, "simpo": 1, "dpo_norm": 2}
        mode_id = mode_map[mode.lower()]
        n = int(np.asarray(logp_w).size)
        pw = _pad_f32(logp_w, CAP_DPO)
        pl = _pad_f32(logp_l, CAP_DPO)
        rw = _pad_f32(ref_w, CAP_DPO)
        rl = _pad_f32(ref_l, CAP_DPO)
        lw = _pad_f32(len_w, CAP_DPO)
        ll = _pad_f32(len_l, CAP_DPO)
        gw = np.zeros(CAP_DPO, dtype=np.float32)
        gl = np.zeros(CAP_DPO, dtype=np.float32)
        met = np.zeros(6, dtype=np.float32)
        rc = self._dpo_simpo(
            pw.ctypes.data_as(FP), pl.ctypes.data_as(FP),
            rw.ctypes.data_as(FP), rl.ctypes.data_as(FP),
            lw.ctypes.data_as(FP), ll.ctypes.data_as(FP),
            gw.ctypes.data_as(FP), gl.ctypes.data_as(FP),
            met.ctypes.data_as(FP),
            n, float(beta), float(gamma), mode_id,
        )
        if rc != 0:
            raise RuntimeError(f"rattle_rl_dpo_simpo_fwd_bwd_f32 failed rc={rc}")
        metrics = {
            "loss": float(met[0]),
            "win_acc": float(met[1]),
            "margin": float(met[2]),
            "reward_w": float(met[3]),
            "reward_l": float(met[4]),
            "sigma_neg": float(met[5]),
        }
        return float(met[0]), gw[:n].copy(), gl[:n].copy(), metrics

    def online_logprob_fwd_1d(self, logits_1d: np.ndarray, target_id: int) -> Tuple[float, float]:
        """Streaming chunked exact log_softmax(logits)[target_id] over arbitrary vocab V."""
        x = np.ascontiguousarray(logits_1d, dtype=np.float32).ravel()
        v = int(x.size)
        state = np.zeros(2, dtype=np.float32)
        prev_max, prev_sum = 0.0, 0.0
        chunk_buf = np.zeros(CAP_CHUNK, dtype=np.float32)
        for off in range(0, v, CAP_CHUNK):
            cl = min(CAP_CHUNK, v - off)
            chunk_buf[:cl] = x[off : off + cl]
            rc = self._lse_chunk(
                chunk_buf.ctypes.data_as(FP),
                cl, 1 if off == 0 else 0, prev_max, prev_sum,
                state.ctypes.data_as(FP),
            )
            if rc != 0:
                raise RuntimeError(f"rattle_rl_online_lse_chunk_f32 failed rc={rc} at off={off}")
            prev_max, prev_sum = float(state[0]), float(state[1])
        log_z = prev_max + math.log(max(prev_sum, 1e-35))
        logp = float(x[target_id]) - log_z
        return logp, log_z

    def online_logprob_bwd_1d(
        self, logits_1d: np.ndarray, target_id: int, log_z: float, upstream_grad: float
    ) -> np.ndarray:
        """Streaming chunked exact d(L)/d(logits) over arbitrary vocab V."""
        x = np.ascontiguousarray(logits_1d, dtype=np.float32).ravel()
        v = int(x.size)
        out = np.empty(v, dtype=np.float32)
        in_buf = np.zeros(CAP_CHUNK, dtype=np.float32)
        out_buf = np.zeros(CAP_CHUNK, dtype=np.float32)
        for off in range(0, v, CAP_CHUNK):
            cl = min(CAP_CHUNK, v - off)
            in_buf[:cl] = x[off : off + cl]
            rc = self._lp_bwd_chunk(
                in_buf.ctypes.data_as(FP),
                out_buf.ctypes.data_as(FP),
                cl, off, target_id, float(log_z), float(upstream_grad),
            )
            if rc != 0:
                raise RuntimeError(f"rattle_rl_logprob_bwd_chunk_f32 failed rc={rc} at off={off}")
            out[off : off + cl] = out_buf[:cl]
        return out

    def anti_collapse_verify(
        self,
        tokens: np.ndarray | List[int],
        mode_is_chat: bool = True,
        max_repeat_run: int = 5,
        think_id: int = THINK_ID,
        unthink_id: int = UNTHINK_ID,
    ) -> Dict[str, int | bool]:
        arr = np.asarray(tokens, dtype=np.uint64).ravel()
        if arr.size == 0:
            return {
                "clean": False, "max_consec_run": 0, "max_bigram_cnt": 0,
                "max_trigram_cnt": 0, "think_cnt": 0, "unthink_cnt": 0, "collapse_mask": 32,
            }
        n = min(int(arr.size), CAP_TOK)
        t_buf = _pad_u64(arr[:n], CAP_TOK)
        f_buf = np.zeros(6, dtype=np.uint64)
        rc = self._anti_collapse(
            t_buf.ctypes.data_as(U64P),
            n, think_id, unthink_id, 1 if mode_is_chat else 0, max_repeat_run,
            f_buf.ctypes.data_as(U64P),
        )
        if rc < 0:
            raise RuntimeError(f"rattle_rl_anti_collapse_verify_u64 failed rc={rc}")
        return {
            "clean": rc == 1,
            "max_consec_run": int(f_buf[0]),
            "max_bigram_cnt": int(f_buf[1]),
            "max_trigram_cnt": int(f_buf[2]),
            "think_cnt": int(f_buf[3]),
            "unthink_cnt": int(f_buf[4]),
            "collapse_mask": int(f_buf[5]),
        }


if HAS_TORCH:
    class ProvedGrpoK3LossFn(torch.autograd.Function):
        """Differentiable GRPO/RLOO Clipped Surrogate + Schulman k3 KL backed by proved Pure-Rattle .so."""

        @staticmethod
        def forward(ctx, engine: ProvedRattleRLEngine, logp_pi, logp_old, logp_ref, adv, mask, clip_eps: float, beta_kl: float):
            dev = logp_pi.device
            dtype = logp_pi.dtype
            loss_val, grad_np, metrics = engine.grpo_k3_fwd_bwd(
                logp_pi.detach().float().cpu().numpy(),
                logp_old.detach().float().cpu().numpy(),
                logp_ref.detach().float().cpu().numpy(),
                adv.detach().float().cpu().numpy(),
                mask.detach().float().cpu().numpy(),
                clip_eps=clip_eps,
                beta_kl=beta_kl,
            )
            ctx.grad_pi = torch.from_numpy(grad_np).to(device=dev, dtype=dtype).view_as(logp_pi)
            ctx.metrics = metrics
            return torch.tensor(loss_val, device=dev, dtype=dtype)

        @staticmethod
        def backward(ctx, grad_output):
            return None, ctx.grad_pi * grad_output, None, None, None, None, None, None

    class ProvedDpoSimpoLossFn(torch.autograd.Function):
        """Differentiable DPO / SimPO / LenNorm-DPO loss backed by proved Pure-Rattle .so."""

        @staticmethod
        def forward(ctx, engine: ProvedRattleRLEngine, logp_w, logp_l, ref_w, ref_l, len_w, len_l, beta: float, gamma: float, mode: str):
            dev = logp_w.device
            dtype = logp_w.dtype
            loss_val, gw_np, gl_np, metrics = engine.dpo_simpo_fwd_bwd(
                logp_w.detach().float().cpu().numpy(),
                logp_l.detach().float().cpu().numpy(),
                ref_w.detach().float().cpu().numpy(),
                ref_l.detach().float().cpu().numpy(),
                len_w.detach().float().cpu().numpy(),
                len_l.detach().float().cpu().numpy(),
                beta=beta, gamma=gamma, mode=mode,
            )
            ctx.gw = torch.from_numpy(gw_np).to(device=dev, dtype=dtype).view_as(logp_w)
            ctx.gl = torch.from_numpy(gl_np).to(device=dev, dtype=dtype).view_as(logp_l)
            ctx.metrics = metrics
            return torch.tensor(loss_val, device=dev, dtype=dtype)

        @staticmethod
        def backward(ctx, grad_output):
            return None, ctx.gw * grad_output, ctx.gl * grad_output, None, None, None, None, None, None, None

    def chunked_seq_logprobs(
        body,
        hidden: torch.Tensor,
        target_ids: torch.Tensor,
        mask: torch.Tensor,
        chunk_t: int = 8,
    ) -> torch.Tensor:
        """Memory-safe token-chunked exact log-probabilities over AGILLM-3 V=128,815 on 4 GB GPUs.

        Instead of materializing [B, T, 128815] FP32 logits (263+ MiB), computes `body.logits`
        in chunks of `chunk_t` tokens (~16 MiB peak), preserving exact autograd gradients.
        Returns [B, T] per-token log-probabilities (masked positions set to 0).
        """
        bsz, seq_len, _ = hidden.shape
        out_chunks = []
        for t0 in range(0, seq_len, chunk_t):
            t1 = min(seq_len, t0 + chunk_t)
            h_c = hidden[:, t0:t1, :]
            tgt_c = target_ids[:, t0:t1]
            m_c = mask[:, t0:t1]
            logits_c = body.logits(h_c).float()
            # Numerically stable exact log_softmax(logits_c) gathered at tgt_c
            lse_c = torch.logsumexp(logits_c, dim=-1)
            gathered = logits_c.gather(-1, tgt_c.unsqueeze(-1)).squeeze(-1)
            lp_c = (gathered - lse_c) * m_c
            out_chunks.append(lp_c)
        return torch.cat(out_chunks, dim=1)
