#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Drop-in formally-gated Pure-Rattle + AVX2/FMA/F16C/Q8_0 CPU Inference Wrapper
for AGILLM-3 700M v21 (+ Mix25 Simplex Refiner & Sparse Chat Rows).

Compatible with `reasoner.py` (`answer`) and `chat_inference.py` (`answer_chat`, `TextRows`).
Reads the merged v21 checkpoint strictly read-only; NEVER touches GPU (`CUDA_VISIBLE_DEVICES=""`).
"""
import ctypes as C
import hashlib
import time
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer
from torch.nn import functional as F

BASE = "9e661027ccbab11cf36f1ce1f60fcc88c6cb0250c99c094a0d8de68813be5a17"
ADAPTER = "fdad1cfb3a41cadfb2ee5066d336044cf0fcfe0eabd2be613c56a4473ed07840"
EXAMPLE = "Multiply a secret number by 2 and subtract 12 to get 6. What is the secret number?"

MODE_MAP = {"fp32": 0, "f16c": 1, "q8": 2}
MODE_NAMES = {0: "fp32", 1: "f16c", 2: "q8"}


def _f32_ptr(t: torch.Tensor) -> C.c_void_p:
    t = t.detach().contiguous().float()
    return C.c_void_p(t.data_ptr())


def _linear(x: torch.Tensor, w: dict, key: str) -> torch.Tensor:
    return F.linear(x, w[key + ".weight"], w.get(key + ".bias"))


def _norm(x: torch.Tensor, w: dict, key: str) -> torch.Tensor:
    return F.layer_norm(x, (x.size(-1),), w[key + ".weight"], w[key + ".bias"])


class Rattle700mLibrary:
    """Binds both the formally verified Pure-Rattle gate library and the AVX2 C engine."""

    def __init__(self, lib_dir: str | Path | None = None):
        d = Path(lib_dir) if lib_dir is not None else Path(__file__).resolve().parent
        self.proved_path = d / "rattle_700m_infer_proved.so"
        self.avx2_path = d / "librattle_700m_avx2.so"
        if not self.proved_path.exists():
            raise FileNotFoundError(f"Missing proved Rattle library: {self.proved_path}")
        if not self.avx2_path.exists():
            raise FileNotFoundError(f"Missing AVX2 engine library: {self.avx2_path}")

        self.proved = C.CDLL(str(self.proved_path))
        self.proved.rattle_700m_verify_gemv_shape.argtypes = [C.c_int64] * 4
        self.proved.rattle_700m_verify_gemv_shape.restype = C.c_int64
        self.proved.rattle_700m_verify_q8_bounds.argtypes = [C.c_int64] * 3
        self.proved.rattle_700m_verify_q8_bounds.restype = C.c_int64
        self.proved.rattle_700m_thread_slice.argtypes = [C.c_int64, C.c_int64, C.c_int64, C.c_void_p]
        self.proved.rattle_700m_thread_slice.restype = C.c_int64
        self.proved.rattle_700m_verify_kv_write.argtypes = [C.c_int64] * 5
        self.proved.rattle_700m_verify_kv_write.restype = C.c_int64
        self.proved.rattle_700m_verify_disjoint.argtypes = [C.c_int64] * 6
        self.proved.rattle_700m_verify_disjoint.restype = C.c_int64
        self.proved.rattle_700m_selfopt_select.argtypes = [C.c_int64, C.c_void_p, C.c_void_p]
        self.proved.rattle_700m_selfopt_select.restype = C.c_int64
        self.proved.rattle_700m_selfopt_admit_winner.argtypes = [C.c_int64] * 4
        self.proved.rattle_700m_selfopt_admit_winner.restype = C.c_int64

        self.c = C.CDLL(str(self.avx2_path))
        self.c.rattle_700m_init_gates.argtypes = [C.c_char_p]
        self.c.rattle_700m_init_gates.restype = C.c_int
        rc = self.c.rattle_700m_init_gates(str(self.proved_path).encode("utf-8"))
        if rc != 0:
            raise RuntimeError(f"rattle_700m_init_gates failed with rc={rc}")

        self.c.rattle_700m_create.argtypes = [C.c_int, C.c_int, C.c_int, C.c_int, C.c_int]
        self.c.rattle_700m_create.restype = C.c_void_p
        self.c.rattle_700m_destroy.argtypes = [C.c_void_p]
        self.c.rattle_700m_destroy.restype = None
        self.c.rattle_700m_set_threads.argtypes = [C.c_void_p, C.c_int]
        self.c.rattle_700m_set_threads.restype = C.c_int
        self.c.rattle_700m_reset_kv.argtypes = [C.c_void_p]
        self.c.rattle_700m_reset_kv.restype = None
        self.c.rattle_700m_reset_stats.argtypes = [C.c_void_p]
        self.c.rattle_700m_reset_stats.restype = None
        self.c.rattle_700m_get_stats.argtypes = [C.c_void_p, C.c_void_p]
        self.c.rattle_700m_get_stats.restype = None

        self.c.rattle_700m_load_layer.argtypes = [C.c_void_p, C.c_int] + [C.c_void_p] * 11
        self.c.rattle_700m_load_layer.restype = C.c_int
        self.c.rattle_700m_load_tail.argtypes = [C.c_void_p] + [C.c_void_p] * 6
        self.c.rattle_700m_load_tail.restype = C.c_int

        self.c.rattle_700m_backbone_forward.argtypes = [C.c_void_p, C.c_int, C.c_void_p, C.c_void_p, C.c_void_p]
        self.c.rattle_700m_backbone_forward.restype = C.c_int
        self.c.rattle_700m_ar_head.argtypes = [C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p]
        self.c.rattle_700m_ar_head.restype = C.c_int
        self.c.rattle_700m_unit_gemv.argtypes = [
            C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p,
            C.c_int, C.c_int, C.c_int, C.c_int,
        ]
        self.c.rattle_700m_unit_gemv.restype = C.c_int

    def selfopt_select(self, gate_ok_list: list[int], median_ns_list: list[int]) -> int:
        n = len(gate_ok_list)
        assert 1 <= n <= 16 and len(median_ns_list) == n
        g_arr = (C.c_int64 * 16)(*(gate_ok_list + [0] * (16 - n)))
        t_arr = (C.c_int64 * 16)(*(median_ns_list + [0] * (16 - n)))
        return int(self.proved.rattle_700m_selfopt_select(n, g_arr, t_arr))

    def selfopt_admit_winner(self, winner_idx: int, winner_gate_ok: int, winner_ns: int, baseline_ns: int) -> bool:
        return int(self.proved.rattle_700m_selfopt_admit_winner(winner_idx, winner_gate_ok, winner_ns, baseline_ns)) == 1


class Rattle700mModel:
    """Drop-in formally-gated Rattle CPU inference model for AGILLM-3 700M v21."""

    def __init__(self):
        self._engine = None
        self._lib = None

    def __del__(self):
        self.close()

    def close(self):
        if getattr(self, "_engine", None) and getattr(self, "_lib", None):
            self._lib.c.rattle_700m_destroy(self._engine)
            self._engine = None

    @classmethod
    def _from_components(
        cls,
        tokenizer_json: str,
        core: dict,
        ar: dict,
        td: dict,
        refiner: dict,
        mode: str = "q8",
        ar_mode: str | None = None,
        threads: int = 8,
        max_seq: int = 512,
        lib_dir: str | Path | None = None,
        t0: float | None = None,
    ) -> "Rattle700mModel":
        if t0 is None:
            t0 = time.perf_counter()
        if mode not in MODE_MAP:
            raise ValueError(f"Unsupported mode={mode!r}; choose from {list(MODE_MAP)}")
        ar_m_name = mode if ar_mode is None else ar_mode
        if ar_m_name not in MODE_MAP:
            raise ValueError(f"Unsupported ar_mode={ar_m_name!r}; choose from {list(MODE_MAP)}")
        mode_id = MODE_MAP[mode]
        ar_mode_id = MODE_MAP[ar_m_name]

        obj = cls()
        obj._lib = Rattle700mLibrary(lib_dir)
        obj.tok = Tokenizer.from_str(tokenizer_json)
        obj.eos = 1
        obj.mode = mode
        obj.ar_mode = ar_m_name
        obj.threads = threads
        obj.max_seq = max_seq

        obj.emb = core["emb.weight"].detach().half()  # [128815, 1024] float16
        obj.vocab = int(ar["proj.weight"].shape[0])
        obj.emb_td = td["emb_think_delta"].detach().contiguous().float()
        obj.r = {k: v.detach().contiguous().float() for k, v in refiner.items()}

        eng = obj._lib.c.rattle_700m_create(obj.vocab, max_seq, mode_id, ar_mode_id, threads)
        if not eng:
            raise RuntimeError("rattle_700m_create rejected parameters or OOM")
        obj._engine = eng

        for i in range(24):
            pref = f"blocks.{i}."
            ln1_w = core[pref + "ln1.weight"].detach().contiguous().float()
            ln1_b = core[pref + "ln1.bias"].detach().contiguous().float()
            qkv_w = torch.cat(
                [
                    core[pref + "mha.q.weight"].detach().float(),
                    core[pref + "mha.k.weight"].detach().float(),
                    core[pref + "mha.v.weight"].detach().float(),
                ],
                dim=0,
            ).contiguous()
            mha_U = core[pref + "mha.U"].detach().contiguous().float()
            oproj_w = core[pref + "mha.proj.weight"].detach().contiguous().float()
            ln2_w = core[pref + "ln2.weight"].detach().contiguous().float()
            ln2_b = core[pref + "ln2.bias"].detach().contiguous().float()
            ff0_w = core[pref + "ff.0.weight"].detach().contiguous().float()
            ff0_b = core[pref + "ff.0.bias"].detach().contiguous().float()
            ff2_w = core[pref + "ff.2.weight"].detach().contiguous().float()
            ff2_b = core[pref + "ff.2.bias"].detach().contiguous().float()
            rc = obj._lib.c.rattle_700m_load_layer(
                eng,
                i,
                _f32_ptr(ln1_w), _f32_ptr(ln1_b),
                _f32_ptr(qkv_w), _f32_ptr(mha_U), _f32_ptr(oproj_w),
                _f32_ptr(ln2_w), _f32_ptr(ln2_b),
                _f32_ptr(ff0_w), _f32_ptr(ff0_b),
                _f32_ptr(ff2_w), _f32_ptr(ff2_b),
            )
            if rc != 0:
                raise RuntimeError(f"rattle_700m_load_layer({i}) failed rc={rc}")

        final_ln_w = core["ln.weight"].detach().contiguous().float()
        final_ln_b = core["ln.bias"].detach().contiguous().float()
        ar_w = ar["proj.weight"].detach().contiguous().float()
        ar_b = ar["proj.bias"].detach().contiguous().float()
        ar_td = td["ar_think_delta"].detach().contiguous().float()
        ar_tb = td["ar_think_bias"].detach().contiguous().float()
        rc = obj._lib.c.rattle_700m_load_tail(
            eng,
            _f32_ptr(final_ln_w), _f32_ptr(final_ln_b),
            _f32_ptr(ar_w), _f32_ptr(ar_b),
            _f32_ptr(ar_td), _f32_ptr(ar_tb),
        )
        if rc != 0:
            raise RuntimeError(f"rattle_700m_load_tail failed rc={rc}")

        obj._ref_k = torch.empty((4, 1, 6, max_seq, 64), dtype=torch.float32)
        obj._ref_v = torch.empty((4, 1, 6, max_seq, 64), dtype=torch.float32)
        obj._ref_pos = 0
        obj._logits_buf = torch.empty((obj.vocab,), dtype=torch.float32)
        obj._h_buf = torch.empty((max_seq, 1024), dtype=torch.float32)
        obj._x_buf = torch.empty((max_seq, 1024), dtype=torch.float32)
        obj._td_buf = torch.empty((max_seq, 1024), dtype=torch.float32)

        obj.pack_elapsed_s = round(time.perf_counter() - t0, 4)
        return obj

    @classmethod
    def from_merged(
        cls,
        path: str = "/dev/shm/v21-080530/agillm3-v21-reasoning-merged.pt",
        mode: str = "q8",
        ar_mode: str | None = None,
        threads: int = 8,
        max_seq: int = 512,
        lib_dir: str | Path | None = None,
        verify_sha: bool = False,
    ) -> "Rattle700mModel":
        t0 = time.perf_counter()
        p = Path(path)
        if verify_sha and p.with_name("SHA256SUMS").exists():
            digest = next(
                row.split()[0]
                for row in p.with_name("SHA256SUMS").read_text().splitlines()
                if row.split()[-1] == p.name
            )
            with open(p, "rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                    raise ValueError("Checkpoint hash mismatch")
        data = torch.load(p, map_location="cpu", mmap=True, weights_only=True)
        if (
            data.get("format") != "agillm3-v21-simplex2-merged-v1"
            or data["adapter_sha256"] != ADAPTER
            or data["source_sha256"] != BASE
        ):
            raise ValueError("Expected a v21 Mix25 v2 standalone checkpoint")
        return cls._from_components(
            data["tokenizer_json"], data["core"], data["ar"], data["think_deltas"], data["refiner"],
            mode=mode, ar_mode=ar_mode, threads=threads, max_seq=max_seq, lib_dir=lib_dir, t0=t0,
        )

    @classmethod
    def from_base_and_adapter(
        cls,
        base_path: str,
        adapter_path: str,
        mode: str = "q8",
        ar_mode: str | None = None,
        threads: int = 8,
        max_seq: int = 512,
        lib_dir: str | Path | None = None,
        verify_sha: bool = True,
    ) -> "Rattle700mModel":
        t0 = time.perf_counter()
        if verify_sha:
            for p, exp in ((base_path, BASE), (adapter_path, ADAPTER)):
                with open(p, "rb") as f:
                    if hashlib.file_digest(f, "sha256").hexdigest() != exp:
                        raise ValueError(f"SHA256 mismatch on {p}")
        data = torch.load(base_path, map_location="cpu", mmap=True, weights_only=True)
        ad = torch.load(adapter_path, map_location="cpu", mmap=True, weights_only=True)
        assert ad["source_sha256"] == BASE and ad["lora_layers"] == 16 and ad["lora_r"] == 16
        assert len(ad["lora"]) == 192 and ad["arm"] == "mix25_simplex"
        core = {k: v.float() for k, v in data["core"].items()}
        ar = {k: v.float() for k, v in data["ar"].items()}
        for weights, pairs in ((core, ad["lora"]), (ar, ad["ar_lora"])):
            for k, A in pairs.items():
                if k.endswith(".lora_A"):
                    mod = k[:-7]
                    weights[mod + ".weight"] = torch.addmm(
                        weights[mod + ".weight"], pairs[mod + ".lora_B"].float(), A.float(), alpha=2.0
                    )
        return cls._from_components(
            data["tokenizer_json"], core, ar, ad["think_deltas"], ad["refiner"],
            mode=mode, ar_mode=ar_mode, threads=threads, max_seq=max_seq, lib_dir=lib_dir, t0=t0,
        )

    def set_threads(self, n_threads: int):
        rc = self._lib.c.rattle_700m_set_threads(self._engine, n_threads)
        if rc != 0:
            raise RuntimeError(f"rattle_700m_set_threads({n_threads}) failed rc={rc}")
        self.threads = n_threads

    def reset_kv(self):
        self._lib.c.rattle_700m_reset_kv(self._engine)
        self._ref_pos = 0

    def reset_stats(self):
        self._lib.c.rattle_700m_reset_stats(self._engine)

    def get_stats(self) -> dict:
        out = (C.c_uint64 * 4)()
        self._lib.c.rattle_700m_get_stats(self._engine, out)
        tot, act = int(out[0]), int(out[1])
        return {
            "ff2_total_neurons": tot,
            "ff2_active_neurons": act,
            "relu_sparsity": round(1.0 - (act / tot), 4) if tot > 0 else 0.0,
            "decode_steps": int(out[2]),
            "prefill_tokens": int(out[3]),
        }

    def encode(self, text: str) -> list[int]:
        return self.tok.encode(text, add_special_tokens=False).ids

    def _backbone_step(self, token_ids: list[int]) -> torch.Tensor:
        B = len(token_ids)
        ids_t = torch.tensor(token_ids, dtype=torch.long)
        x = self._x_buf[:B]
        td = self._td_buf[:B]
        h_out = self._h_buf[:B]

        td.zero_()
        m0 = ids_t == 128798
        m1 = ids_t == 128799
        if m0.any():
            td[m0] = self.emb_td[0]
        if m1.any():
            td[m1] = self.emb_td[1]
        x.copy_(self.emb[ids_t].float())
        x.add_(td)

        rc = self._lib.c.rattle_700m_backbone_forward(
            self._engine, B,
            C.c_void_p(x.data_ptr()),
            C.c_void_p(td.data_ptr()),
            C.c_void_p(h_out.data_ptr()),
        )
        if rc != 0:
            raise RuntimeError(f"rattle_700m_backbone_forward failed rc={rc}")
        return h_out.unsqueeze(0)  # [1, B, 1024]

    def _refine_step(self, h0: torch.Tensor, passes: int) -> torch.Tensor:
        w = self.r
        n = h0.size(1)
        pos = self._ref_pos
        if self._lib.proved.rattle_700m_verify_kv_write(24 + passes - 1, pos, n, self.max_seq, 28) != 1:
            raise RuntimeError(f"Proved KV gate rejected refiner write pos={pos} n={n} passes={passes}")

        h = _norm(_linear(h0, w, "in_proj.0"), w, "in_proj.1")
        z0 = h.new_full((1, n, 64), 1.0 / 64.0)
        u, t, x = z0, 1.0, h
        end = pos + n
        for j in range(passes):
            if j:
                t = 0.00125
                u = t * z0 + (1.0 - t) * p
                x = 0.25 * h + 0.75 * state
            x = x + _linear(torch.cat((u - 1.0 / 64.0, u.new_full((1, n, 1), t)), dim=-1), w, "cond")
            q, k, v = (
                _linear(_norm(x, w, "block.ln1"), w, "block.qkv")
                .view(1, n, 3, 6, 64)
                .permute(2, 0, 3, 1, 4)
                .unbind()
            )
            self._ref_k[j, :, :, pos:end, :].copy_(k)
            self._ref_v[j, :, :, pos:end, :].copy_(v)
            kk = self._ref_k[j, :, :, :end, :]
            vv = self._ref_v[j, :, :, :end, :]
            att = F.scaled_dot_product_attention(q, kk, vv, is_causal=(n > 1))
            x = x + _linear(att.transpose(1, 2).reshape(1, n, 384), w, "block.o_proj")
            state = x + _linear(F.gelu(_linear(_norm(x, w, "block.ln2"), w, "block.ff.0")), w, "block.ff.3")
            p = _linear(state, w, "simplex_head").softmax(-1)
        self._ref_pos = end
        return h0[:, -1, :] + _linear(_norm(state[:, -1, :] + _linear(p[:, -1, :], w, "simplex_val"), w, "out_ln"), w, "out_proj")

    def _ar_step(self, h_last: torch.Tensor, rows=None) -> tuple[int, torch.Tensor]:
        h_c = h_last.detach().contiguous().float().view(-1)
        argmax_out = C.c_int64(0)
        rc = self._lib.c.rattle_700m_ar_head(
            self._engine,
            C.c_void_p(h_c.data_ptr()),
            C.c_void_p(self._logits_buf.data_ptr()),
            C.byref(argmax_out),
        )
        if rc != 0:
            raise RuntimeError(f"rattle_700m_ar_head failed rc={rc}")
        if rows is not None:
            rows.apply(h_c, self._logits_buf)
            return int(self._logits_buf.argmax().item()), self._logits_buf
        return int(argmax_out.value), self._logits_buf

    @torch.inference_mode()
    def generate_tokens(
        self,
        prompt_tokens: list[int],
        passes: int = 1,
        limit: int = 96,
        rows=None,
    ) -> dict:
        if passes not in (1, 2, 3, 4) or not (1 <= limit <= 128):
            raise ValueError("Invalid generation settings")
        if len(prompt_tokens) + limit > self.max_seq:
            raise ValueError(f"Sequence exceeds max_seq={self.max_seq}")

        # Keep PyTorch at 1 thread so its OpenMP pool never contends with librattle_700m_avx2.so
        prev_torch_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            self.reset_kv()
            self.reset_stats()
            t_start = time.perf_counter()
            t_bb = 0.0
            t_ref = 0.0
            t_ar = 0.0
            t_prefill = 0.0

            output = []
            cur_ids = prompt_tokens
            for step in range(limit):
                ta = time.perf_counter()
                h_seq = self._backbone_step(cur_ids)
                tb = time.perf_counter()
                h_last = self._refine_step(h_seq, passes)
                tc = time.perf_counter()
                tok, _ = self._ar_step(h_last, rows=rows)
                td = time.perf_counter()

                if step == 0:
                    t_prefill = td - ta
                t_bb += tb - ta
                t_ref += tc - tb
                t_ar += td - tc

                if tok == self.eos:
                    break
                output.append(tok)
                cur_ids = [tok]

            elapsed = time.perf_counter() - t_start
            stats = self.get_stats()
            n_out = len(output)
            return {
                "text": self.tok.decode(output, skip_special_tokens=True),
                "token_ids": output,
                "tokens": n_out,
                "k": passes,
                "elapsed_s": round(elapsed, 4),
                "tok_s": round(n_out / elapsed, 2) if elapsed > 0 and n_out > 0 else 0.0,
                "prefill_s": round(t_prefill, 4),
                "backbone_s": round(t_bb, 4),
                "refine_s": round(t_ref, 4),
                "ar_s": round(t_ar, 4),
                "relu_sparsity": stats["relu_sparsity"],
                "finish_reason": "length" if n_out == limit else "eos",
            }
        finally:
            torch.set_num_threads(prev_torch_threads)

    @torch.inference_mode()
    def answer(self, question: str, passes: int = 1, limit: int = 96) -> dict:
        prompt = f"User: {question}\nReason step by step.\nAssistant:"
        tokens = self.encode(prompt)
        if len(tokens) > 160:
            raise ValueError("Please shorten your question to fit 160 input tokens including the prompt.")
        return self.generate_tokens(tokens, passes=passes, limit=limit, rows=None)

    @torch.inference_mode()
    def answer_chat(self, question: str, rows=None, passes: int = 1, limit: int = 64, prompt: str | None = None) -> dict:
        txt = prompt if prompt is not None else f"User: {question.strip()}\nAssistant:"
        tokens = self.encode(txt)
        if len(tokens) > self.max_seq - limit:
            raise ValueError("Please shorten your question.")
        res = self.generate_tokens(tokens, passes=passes, limit=limit, rows=rows)
        res["mode"] = "chat"
        return res
