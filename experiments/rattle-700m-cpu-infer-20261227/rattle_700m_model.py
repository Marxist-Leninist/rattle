#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Drop-in formally-gated Pure-Rattle + AVX2/FMA/F16C/Q8_0 CPU Inference Wrapper
for AGILLM-3 700M v21 (+ Mix25 Simplex Refiner & Sparse Chat Rows).

Compatible with `reasoner.py` (`answer`) and `chat_inference.py` (`answer_chat`, `TextRows`).
Reads the merged v21 checkpoint strictly read-only; NEVER touches GPU (`CUDA_VISIBLE_DEVICES=""`).
"""
from collections import Counter, defaultdict
import ctypes as C
import hashlib
import json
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


class ReasoningDraft:
    """Exact reasoning structural token drafter matching speed/fast.py:Draft.

    Proposes up to 3 next tokens based only on already-generated token IDs.
    Every proposed token must pass exact full-model verification.
    """

    def __init__(self, tok: Tokenizer):
        numbers = {n for s, n in tok.get_vocab().items() if s.isascii() and s.isdigit()}
        self.normal = lambda n: -1 if n in numbers else n
        rules = defaultdict(Counter)
        a = "Ones: #+#=# (digit #, carry #). Tens: #+#+#=#"
        short = a + ". Combine: #."
        long = a + " (digit #, carry #). Hundreds: #+#+#=#. Combine: #."
        sub = "Ones: #-#=#. Higher digits: #-#=#. Combine: #."
        borrow = sub.replace("Ones: ", "Ones: borrow # so ")
        slots = [
            short, long, sub, borrow,
            "Add # to #: " + short + " Divide by #: #/#=#.",
            "Subtract # from #: " + sub + " Divide by #: #/#=#.",
            "First add #+#: " + short + " Next subtract #-#: " + sub,
            "Multiply #*#=#. Then add #+#: " + short,
            "Multiply #*#=#. Then subtract #-#: " + sub,
            "Boxes hold #*#=#. Add #: " + short,
            "After buying #+#: " + short + " After giving #: " + sub,
            "Cost is #*#=#. Change #-#: " + sub,
        ]
        for pattern in slots:
            seq = [
                self.normal(n)
                for n in tok.encode(" <think>" + pattern.replace("#", "5") + "</think>\nAnswer: 5", add_special_tokens=False).ids
            ]
            for i in range(1, len(seq)):
                for length in range(1, min(i, 12) + 1):
                    rules[tuple(seq[i - length : i])][seq[i]] += 1
        self.rules = {k: v.most_common(1)[0][0] for k, v in rules.items()}

    def propose(self, output: list[int]) -> list[int]:
        ctx = [self.normal(t) for t in output[-12:]]
        proposed = []
        for _ in range(3):
            for m in range(min(len(ctx), 12), 0, -1):
                x = self.rules.get(tuple(ctx[-m:]))
                if x is not None:
                    break
            else:
                break
            if x < 0:
                break
            proposed.append(x)
            ctx.append(x)
        return proposed


class ChatTextDraft:
    """Exact chat next-token proposal table matching speed/fast.py:TextDraft & mt_weight_edit_v4.

    Accepts either a proposals.json file path or an in-memory [[ids, v], ...] list.
    Every proposed token must pass exact full-model verification.
    """

    def __init__(self, proposals_source: str | Path | list):
        if isinstance(proposals_source, (str, Path)):
            with open(proposals_source, "r", encoding="utf-8") as f:
                raw = json.load(f)
        else:
            raw = proposals_source
        self.rules = {tuple(ids): int(v) for ids, v in raw}

    def propose(self, ids: list[int]) -> list[int]:
        ctx = list(ids[-4:])
        result = []
        for _ in range(3):
            for size in range(min(4, len(ctx)), 0, -1):
                v = self.rules.get(tuple(ctx[-size:]))
                if v is not None:
                    break
            else:
                break
            result.append(v)
            ctx.append(v)
        return result


def route_v3(question: str) -> str:
    """Hardened Auto-router fixing bare-number banter misroutes (e.g. 'not 2', 'my 1st message')."""
    import re
    q = re.sub(r"\bAGILLM[ -]?3\b|\b(?:v21|700M)\b", "model", str(question or "").strip(), flags=re.I)
    q = re.sub(r"(?<=[A-Za-z])-(?=[A-Za-z])", " ", q)
    # Strip turn/ordinal references so "what was my 1st message?" stays in chat
    q_no_ord = re.sub(r"\b(?:1st|2nd|3rd|\d+th|turn\s+\d+|message\s+\d+)\b", "", q, flags=re.I)
    # Explicit arithmetic expression or algebraic term (e.g. 3x + 13 = 28, 37 + 15)
    if re.search(r"\d+\s*[-+×÷=*/%<>^]\s*\d+|\b\d+\s*[a-zA-Z]\b", q_no_ord):
        return "reason"
    # Explicit puzzle / math / ordering cues
    if re.search(
        r"\b(?:oldest|tallest|youngest|smallest|older|younger|earlier|later than|"
        r"longest|shortest|reverse|letters|alphabetical|sort(?!\s+of\b)|"
        r"multiply|subtract|divide|sum|difference|twice|plus|minus|calculate|"
        r"solve|puzzle|step by step|greater|less than|how many|total|count|"
        r"in order|left over|secret number|find\s+[a-z])\b",
        q_no_ord,
        flags=re.I,
    ):
        return "reason"
    # Multiple numbers combined with a word-problem cue or question mark
    nums = re.findall(r"\b\d+(?:\.\d+)?\b", q_no_ord)
    if len(nums) >= 2 and ("?" in q_no_ord or re.search(r"\b(?:bought|gave|left|cost|change|boxes|hold|each|per|more|fewer)\b", q_no_ord, flags=re.I)):
        return "reason"
    return "chat"


def _escape_role_markers(text: str) -> str:
    import re
    s = str(text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    return re.sub(r"(?im)^(\s*)(user|assistant)\s*:", r"\1[\2]:", s)


def normalize_history(history) -> list[dict[str, str]]:
    if not history:
        return []
    pairs: list[dict[str, str]] = []
    pending_user: str | None = None
    for item in history:
        if not isinstance(item, dict):
            continue
        if "user" in item and "assistant" in item:
            u = str(item.get("user") or "").strip()
            a = str(item.get("assistant") or "").strip()
            if u and a:
                pairs.append({"user": u, "assistant": a})
        elif "role" in item:
            role = str(item.get("role") or "").strip().lower()
            txt = str(item.get("text") if "text" in item else item.get("content", "")).strip()
            if not txt:
                continue
            if role == "user":
                pending_user = txt
            elif role == "assistant" and pending_user is not None:
                pairs.append({"user": pending_user, "assistant": txt})
                pending_user = None
    return pairs


def pack_multi_turn(
    prompt: str,
    history,
    encode_fn,
    max_prompt_tokens: int = 384,
    mode: str = "chat",
) -> tuple[list[int], int, int, str]:
    """Pack newest complete exchanges + current user message inside max_prompt_tokens (matches mt_weight_edit_v4)."""
    q_clean = _escape_role_markers(prompt)
    if not q_clean:
        raise ValueError("Prompt must be non-empty.")
    suffix = "\nReason step by step.\nAssistant:" if mode == "reason" else "\nAssistant:"
    tail_text = f"User: {q_clean}{suffix}"
    tail_ids = encode_fn(tail_text)
    if len(tail_ids) > max_prompt_tokens:
        raise ValueError(f"Current message exceeds {max_prompt_tokens} input tokens.")

    pairs = normalize_history(history)
    total = len(pairs)
    chosen: list[str] = []
    cur_len = len(tail_ids)
    for turn in reversed(pairs):
        u_txt = _escape_role_markers(turn["user"])
        a_txt = _escape_role_markers(turn["assistant"])
        block = f"User: {u_txt}\nAssistant: {a_txt}\n"
        b_ids = encode_fn(block)
        if cur_len + len(b_ids) > max_prompt_tokens:
            break
        chosen.append(block)
        cur_len += len(b_ids)
    chosen.reverse()
    full_text = "".join(chosen) + tail_text
    full_ids = encode_fn(full_text)
    while len(full_ids) > max_prompt_tokens and chosen:
        chosen.pop(0)
        full_text = "".join(chosen) + tail_text
        full_ids = encode_fn(full_text)
    return full_ids, len(chosen), total, full_text


class WeightEditV4Overlay:
    """Loads Multi-Turn AlphaEdit v4/v4.1 checkpoint (Layer-23 sparse B@A + 496-row LM head + draft table)."""

    def __init__(self, path: str | Path):
        p = Path(path)
        self.path = str(p)
        with open(p, "rb") as f:
            self.sha256 = hashlib.file_digest(f, "sha256").hexdigest()
        d = torch.load(p, map_location="cpu", weights_only=True)
        self.ff2_A = d["ff2_A"].detach().contiguous().float()
        self.ff2_B = d["ff2_B"].detach().contiguous().float()
        self.rank = int(self.ff2_A.shape[0])
        self.ids = d["ids"].detach().contiguous().long()
        self.lm_weight = d["lm_weight"].detach().contiguous().float()
        self.lm_bias = d["lm_bias"].detach().contiguous().float()
        self.drafter = ChatTextDraft(d["draft"]) if d.get("draft") else None
        self.meta = {k: d[k] for k in ("version", "rank", "vocab_subset", "k0_drift") if k in d}

    def apply(self, x: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        logits[..., 128798:128800] = -torch.inf
        logits[..., self.ids] = F.linear(x, self.lm_weight, self.lm_bias)
        return logits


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
        self.proved.rattle_700m_spec_width.argtypes = [C.c_int64] * 2
        self.proved.rattle_700m_spec_width.restype = C.c_int64
        self.proved.rattle_700m_spec_accept.argtypes = [C.c_int64] * 6
        self.proved.rattle_700m_spec_accept.restype = C.c_int64
        self.proved.rattle_700m_spec_keep.argtypes = [C.c_int64] * 4
        self.proved.rattle_700m_spec_keep.restype = C.c_int64
        self.proved.rattle_700m_verify_kv_rollback.argtypes = [C.c_int64] * 3
        self.proved.rattle_700m_verify_kv_rollback.restype = C.c_int64
        self.proved.rattle_700m_verify_ff2_overlay.argtypes = [C.c_int64] * 3
        self.proved.rattle_700m_verify_ff2_overlay.restype = C.c_int64
        self.proved.rattle_700m_verify_prefix_reuse.argtypes = [C.c_int64] * 4
        self.proved.rattle_700m_verify_prefix_reuse.restype = C.c_int64
        self.proved.rattle_700m_verify_chat_mask.argtypes = [C.c_int64] * 3
        self.proved.rattle_700m_verify_chat_mask.restype = C.c_int64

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
        self.c.rattle_700m_get_kv_len.argtypes = [C.c_void_p]
        self.c.rattle_700m_get_kv_len.restype = C.c_int
        self.c.rattle_700m_rollback_kv.argtypes = [C.c_void_p, C.c_int]
        self.c.rattle_700m_rollback_kv.restype = C.c_int
        self.c.rattle_700m_load_ff2_overlay.argtypes = [C.c_void_p, C.c_int, C.c_void_p, C.c_void_p]
        self.c.rattle_700m_load_ff2_overlay.restype = C.c_int
        self.c.rattle_700m_set_chat_overlay.argtypes = [C.c_void_p, C.c_int]
        self.c.rattle_700m_set_chat_overlay.restype = C.c_int
        self.c.rattle_700m_reset_stats.argtypes = [C.c_void_p]
        self.c.rattle_700m_reset_stats.restype = None
        self.c.rattle_700m_get_stats.argtypes = [C.c_void_p, C.c_void_p]
        self.c.rattle_700m_get_stats.restype = None
        self.c.rattle_700m_get_layer23_tap.argtypes = [C.c_void_p, C.c_int, C.c_void_p, C.c_void_p]
        self.c.rattle_700m_get_layer23_tap.restype = C.c_int

        self.c.rattle_700m_load_layer.argtypes = [C.c_void_p, C.c_int] + [C.c_void_p] * 11
        self.c.rattle_700m_load_layer.restype = C.c_int
        self.c.rattle_700m_load_tail.argtypes = [C.c_void_p] + [C.c_void_p] * 6
        self.c.rattle_700m_load_tail.restype = C.c_int

        self.c.rattle_700m_backbone_forward.argtypes = [C.c_void_p, C.c_int, C.c_void_p, C.c_void_p, C.c_void_p]
        self.c.rattle_700m_backbone_forward.restype = C.c_int
        self.c.rattle_700m_ar_head.argtypes = [C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p]
        self.c.rattle_700m_ar_head.restype = C.c_int
        self.c.rattle_700m_ar_head_batch.argtypes = [C.c_void_p, C.c_int, C.c_void_p, C.c_void_p, C.c_void_p]
        self.c.rattle_700m_ar_head_batch.restype = C.c_int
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
        obj._kv_tokens: list[int] = []
        obj._kv_passes: int = 0
        obj._kv_overlay: int = -1
        obj._v4_edit: WeightEditV4Overlay | None = None
        obj._logits_buf = torch.empty((obj.vocab,), dtype=torch.float32)
        obj._logits_batch_buf = torch.empty((4, obj.vocab), dtype=torch.float32)
        obj._argmax_batch_buf = (C.c_int64 * 8)()
        obj._h_buf = torch.empty((max_seq, 1024), dtype=torch.float32)
        obj._x_buf = torch.empty((max_seq, 1024), dtype=torch.float32)
        obj._td_buf = torch.empty((max_seq, 1024), dtype=torch.float32)
        obj._reason_draft = None
        obj._chat_draft_cache = {}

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

    def load_weight_edit_v4(self, path: str | Path) -> WeightEditV4Overlay:
        ov = WeightEditV4Overlay(path)
        rc = self._lib.c.rattle_700m_load_ff2_overlay(
            self._engine,
            ov.rank,
            _f32_ptr(ov.ff2_A),
            _f32_ptr(ov.ff2_B),
        )
        if rc != 0:
            raise RuntimeError(f"rattle_700m_load_ff2_overlay(rank={ov.rank}) failed rc={rc}")
        self._v4_edit = ov
        self.reset_kv()
        return ov

    def update_v4_overlay(
        self,
        ff2_A: torch.Tensor,
        ff2_B: torch.Tensor,
        lm_weight: torch.Tensor,
        lm_bias: torch.Tensor,
    ):
        """Hot-swap Layer-23 AlphaEdit + 496-row LM head tensors in-place (for on-policy RL)."""
        if self._v4_edit is None:
            raise RuntimeError("Call load_weight_edit_v4() before update_v4_overlay().")
        A_c = ff2_A.detach().contiguous().float()
        B_c = ff2_B.detach().contiguous().float()
        rc = self._lib.c.rattle_700m_load_ff2_overlay(
            self._engine,
            int(A_c.shape[0]),
            _f32_ptr(A_c),
            _f32_ptr(B_c),
        )
        if rc != 0:
            raise RuntimeError(f"rattle_700m_load_ff2_overlay failed rc={rc}")
        self._v4_edit.ff2_A = A_c
        self._v4_edit.ff2_B = B_c
        self._v4_edit.rank = int(A_c.shape[0])
        self._v4_edit.lm_weight = lm_weight.detach().contiguous().float()
        self._v4_edit.lm_bias = lm_bias.detach().contiguous().float()
        self.reset_kv()

    def get_layer23_tap(self, B: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Read exact Layer-23 pre-final-LN x [B, 1024] and ReLU(ff.0) [B, 4096] from last backbone call."""
        x23 = torch.empty((B, 1024), dtype=torch.float32)
        ff23 = torch.empty((B, 4096), dtype=torch.float32)
        rc = self._lib.c.rattle_700m_get_layer23_tap(
            self._engine, int(B),
            C.c_void_p(x23.data_ptr()),
            C.c_void_p(ff23.data_ptr()),
        )
        if rc != 0:
            raise RuntimeError(f"rattle_700m_get_layer23_tap(B={B}) failed rc={rc}")
        return x23, ff23

    def set_chat_overlay(self, enabled: bool):
        val = 1 if enabled else 0
        rc = self._lib.c.rattle_700m_set_chat_overlay(self._engine, val)
        if rc != 0:
            raise RuntimeError(f"rattle_700m_set_chat_overlay({val}) failed rc={rc}")

    def reset_kv(self):
        self._lib.c.rattle_700m_reset_kv(self._engine)
        self._ref_pos = 0
        self._kv_tokens = []
        self._kv_passes = 0
        self._kv_overlay = -1

    def get_kv_len(self) -> int:
        return int(self._lib.c.rattle_700m_get_kv_len(self._engine))

    def rollback_kv(self, keep_len: int):
        if self._lib.proved.rattle_700m_verify_kv_rollback(self._ref_pos, keep_len, self.max_seq) != 1:
            raise RuntimeError(f"Proved KV rollback gate rejected refiner rewind cur={self._ref_pos} keep={keep_len}")
        rc = self._lib.c.rattle_700m_rollback_kv(self._engine, int(keep_len))
        if rc != 0:
            raise RuntimeError(f"rattle_700m_rollback_kv({keep_len}) failed rc={rc}")
        self._ref_pos = int(keep_len)
        self._kv_tokens = self._kv_tokens[: int(keep_len)]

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

    def _get_reason_draft(self) -> ReasoningDraft:
        if self._reason_draft is None:
            self._reason_draft = ReasoningDraft(self.tok)
        return self._reason_draft

    def _get_chat_draft(self, proposals_path: str | Path | None = None) -> ChatTextDraft:
        if proposals_path is None:
            cand = Path(__file__).resolve().parent / "speed" / "proposals.json"
            if not cand.exists():
                cand = Path(__file__).resolve().parent / "proposals.json"
            proposals_path = cand
        key = str(Path(proposals_path).resolve())
        if key not in self._chat_draft_cache:
            self._chat_draft_cache[key] = ChatTextDraft(key)
        return self._chat_draft_cache[key]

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

    def _refine_step(self, h0: torch.Tensor, passes: int, return_all: bool = False) -> torch.Tensor:
        w = self.r
        n = h0.size(1)
        pos = self._ref_pos
        if self._lib.proved.rattle_700m_verify_kv_write(24 + passes - 1, pos, n, self.max_seq, 28) != 1:
            raise RuntimeError(f"Proved KV gate rejected refiner write pos={pos} n={n} passes={passes}")

        h = _norm(_linear(h0, w, "in_proj.0"), w, "in_proj.1")
        z0 = h.new_full((1, n, 64), 1.0 / 64.0)
        u, t, x = z0, 1.0, h
        end = pos + n
        # Explicit bottom-right causal mask handles BOTH prefill (pos == 0) and speculative verify (pos > 0, n > 1).
        mask = torch.full((n, end), -torch.inf, dtype=h0.dtype).triu_(pos + 1) if n > 1 else None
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
            att = F.scaled_dot_product_attention(q, kk, vv, attn_mask=mask)
            x = x + _linear(att.transpose(1, 2).reshape(1, n, 384), w, "block.o_proj")
            state = x + _linear(F.gelu(_linear(_norm(x, w, "block.ln2"), w, "block.ff.0")), w, "block.ff.3")
            p = _linear(state, w, "simplex_head").softmax(-1)
        self._ref_pos = end
        if return_all:
            return h0[0] + _linear(_norm(state[0] + _linear(p[0], w, "simplex_val"), w, "out_ln"), w, "out_proj")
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

    def _ar_step_batch(self, h_all: torch.Tensor, rows=None) -> list[int]:
        h_c = h_all.detach().contiguous().float()
        if h_c.dim() == 1:
            h_c = h_c.unsqueeze(0)
        B = int(h_c.size(0))
        if B == 1:
            tok, _ = self._ar_step(h_c, rows=rows)
            return [tok]
        if rows is None:
            rc = self._lib.c.rattle_700m_ar_head_batch(
                self._engine,
                B,
                C.c_void_p(h_c.data_ptr()),
                C.c_void_p(0),
                self._argmax_batch_buf,
            )
            if rc != 0:
                raise RuntimeError(f"rattle_700m_ar_head_batch(B={B}, reg) failed rc={rc}")
            return [int(self._argmax_batch_buf[i]) for i in range(B)]
        logits_b = self._logits_batch_buf[:B]
        rc = self._lib.c.rattle_700m_ar_head_batch(
            self._engine,
            B,
            C.c_void_p(h_c.data_ptr()),
            C.c_void_p(logits_b.data_ptr()),
            self._argmax_batch_buf,
        )
        if rc != 0:
            raise RuntimeError(f"rattle_700m_ar_head_batch(B={B}, logits) failed rc={rc}")
        rows.apply(h_c, logits_b)
        return logits_b.argmax(-1).tolist()

    @torch.inference_mode()
    def generate_tokens(
        self,
        prompt_tokens: list[int],
        passes: int = 1,
        limit: int = 96,
        rows=None,
        use_chat_overlay: bool = False,
    ) -> dict:
        if passes not in (1, 2, 3, 4) or not (1 <= limit <= 128):
            raise ValueError("Invalid generation settings")
        if len(prompt_tokens) + limit > self.max_seq:
            raise ValueError(f"Sequence exceeds max_seq={self.max_seq}")

        # Keep PyTorch at 1 thread so its OpenMP pool never contends with librattle_700m_avx2.so
        prev_torch_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            self.set_chat_overlay(use_chat_overlay)
            self.reset_kv()
            self.reset_stats()
            self._kv_passes = passes
            self._kv_overlay = 1 if use_chat_overlay else 0
            t_start = time.perf_counter()
            t_bb = 0.0
            t_ref = 0.0
            t_ar = 0.0
            t_prefill = 0.0

            output = []
            cur_ids = prompt_tokens
            calls = 0
            for step in range(limit):
                ta = time.perf_counter()
                h_seq = self._backbone_step(cur_ids)
                tb = time.perf_counter()
                h_last = self._refine_step(h_seq, passes, return_all=False)
                tc = time.perf_counter()
                tok, _ = self._ar_step(h_last, rows=rows)
                td = time.perf_counter()
                self._kv_tokens.extend(cur_ids)
                calls += 1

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
                "decoder": "Rattle AVX2 serial",
                "text": self.tok.decode(output, skip_special_tokens=True),
                "token_ids": output,
                "id_digest": hashlib.sha256(json.dumps(output).encode()).hexdigest(),
                "tokens": n_out,
                "forward_calls": calls,
                "drafted": 0,
                "accepted": 0,
                "kv_reused_tokens": 0,
                "prefill_new_tokens": len(prompt_tokens),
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
    def generate_tokens_spec(
        self,
        prompt_tokens: list[int],
        drafter,
        passes: int = 1,
        limit: int = 96,
        rows=None,
        max_draft: int = 3,
        abort_after: int = 10,
        min_accept_ratio: float = 0.32,
        use_chat_overlay: bool = False,
        reuse_kv: bool = False,
        repeat_guard: bool = False,
    ) -> dict:
        if passes not in (1, 2, 3, 4) or not (1 <= limit <= 128):
            raise ValueError("Invalid generation settings")
        if len(prompt_tokens) + limit > self.max_seq:
            raise ValueError(f"Sequence exceeds max_seq={self.max_seq}")

        prev_torch_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            self.set_chat_overlay(use_chat_overlay)
            self.reset_stats()
            proved = self._lib.proved
            ov_flag = 1 if use_chat_overlay else 0

            # Formally-gated O(1) incremental multi-turn KV-cache prefix reuse
            lcp = 0
            if (
                reuse_kv
                and self._kv_overlay == ov_flag
                and passes <= self._kv_passes
                and len(self._kv_tokens) > 0
                and len(self._kv_tokens) == self.get_kv_len() == self._ref_pos
            ):
                max_lcp = min(len(self._kv_tokens), len(prompt_tokens) - 1)
                while lcp < max_lcp and self._kv_tokens[lcp] == prompt_tokens[lcp]:
                    lcp += 1

            t_start = time.perf_counter()
            t_bb = 0.0
            t_ref = 0.0
            t_ar = 0.0

            if lcp > 0:
                if proved.rattle_700m_verify_prefix_reuse(len(self._kv_tokens), lcp, len(prompt_tokens), self.max_seq) != 1:
                    raise RuntimeError(
                        f"Proved prefix-reuse gate rejected cached={len(self._kv_tokens)} lcp={lcp} new={len(prompt_tokens)}"
                    )
                self.rollback_kv(lcp)
                prefill_chunk = prompt_tokens[lcp:]
            else:
                self.reset_kv()
                self._kv_passes = passes
                self._kv_overlay = ov_flag
                prefill_chunk = prompt_tokens

            # Prefill new prompt suffix (or full prompt on cold turn) and obtain first token
            ta = time.perf_counter()
            h_seq = self._backbone_step(prefill_chunk)
            tb = time.perf_counter()
            h_last = self._refine_step(h_seq, passes, return_all=False)
            tc = time.perf_counter()
            first, _ = self._ar_step(h_last, rows=rows)
            td = time.perf_counter()
            self._kv_tokens.extend(prefill_chunk)

            t_prefill = td - ta
            t_bb += tb - ta
            t_ref += tc - tb
            t_ar += td - tc

            ids = [first]
            calls = 1
            drafted = 0
            rollbacks = 0
            looped = False

            while len(ids) < limit and ids[-1] != self.eos:
                prior = self.get_kv_len()
                if prior != self._ref_pos or prior != len(self._kv_tokens):
                    raise RuntimeError(f"KV desync backbone={prior} refiner={self._ref_pos} toks={len(self._kv_tokens)}")

                draft = drafter.propose(ids) if drafter is not None else []
                # Same adaptive productivity gate as speed/fast.py
                if drafted >= abort_after and (len(ids) - calls) < drafted * min_accept_ratio:
                    draft = []

                avail = min(len(draft), max_draft)
                width = int(proved.rattle_700m_spec_width(avail, limit - len(ids)))
                if not (0 <= width <= 3):
                    raise RuntimeError(f"Proved spec_width out of bounds: {width}")
                draft = draft[:width]
                drafted += width

                seq = [ids[-1], *draft]
                ta = time.perf_counter()
                h_seq = self._backbone_step(seq)
                tb = time.perf_counter()
                h_out = self._refine_step(h_seq, passes, return_all=(width > 0))
                tc = time.perf_counter()
                pred = self._ar_step_batch(h_out, rows=rows)
                td = time.perf_counter()
                self._kv_tokens.extend(seq)

                t_bb += tb - ta
                t_ref += tc - tb
                t_ar += td - tc
                calls += 1

                p_pad = (pred + [0, 0, 0])[:3]
                d_pad = (draft + [-1, -1, -1])[:3]
                take = int(proved.rattle_700m_spec_accept(
                    p_pad[0], p_pad[1], p_pad[2],
                    d_pad[0], d_pad[1], d_pad[2],
                ))
                if not (1 <= take <= width + 1):
                    raise RuntimeError(f"Proved spec_accept out of bounds: take={take} width={width}")

                if take < width + 1:
                    keep = int(proved.rattle_700m_spec_keep(prior, take, width, self.max_seq))
                    if keep < 0 or not (prior < keep <= prior + width):
                        raise RuntimeError(f"Proved spec_keep rejected prior={prior} take={take} width={width} -> {keep}")
                    self.rollback_kv(keep)
                    rollbacks += 1

                for tok in pred[:take]:
                    ids.append(tok)
                    if tok == self.eos:
                        break

                if repeat_guard and ids[-1] != self.eos:
                    if any(len(ids) >= 4 * w and ids[-w:] * 4 == ids[-4 * w:] for w in (1, 2, 3, 4, 5)):
                        looped = True
                        break

            ended = bool(ids and ids[-1] == self.eos)
            if ended:
                ids.pop()

            elapsed = time.perf_counter() - t_start
            stats = self.get_stats()
            n_out = len(ids)
            accepted = max(0, n_out + int(ended) - calls)
            return {
                "decoder": "Rattle AVX2 + verified-prefix spec" + (" + KV-reuse" if lcp > 0 else ""),
                "text": self.tok.decode(ids, skip_special_tokens=True),
                "token_ids": ids,
                "id_digest": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                "tokens": n_out,
                "forward_calls": calls,
                "drafted": drafted,
                "accepted": accepted,
                "rollbacks": rollbacks,
                "kv_reused_tokens": lcp,
                "prefill_new_tokens": len(prefill_chunk),
                "prompt_tokens": len(prompt_tokens),
                "k": passes,
                "elapsed_s": round(elapsed, 4),
                "tok_s": round(n_out / elapsed, 2) if elapsed > 0 and n_out > 0 else 0.0,
                "prefill_s": round(t_prefill, 4),
                "backbone_s": round(t_bb, 4),
                "refine_s": round(t_ref, 4),
                "ar_s": round(t_ar, 4),
                "relu_sparsity": stats["relu_sparsity"],
                "finish_reason": "eos" if ended else ("repeat" if looped else "length"),
            }
        finally:
            torch.set_num_threads(prev_torch_threads)

    @torch.inference_mode()
    def answer(self, question: str, passes: int = 1, limit: int = 96) -> dict:
        prompt = f"User: {question}\nReason step by step.\nAssistant:"
        tokens = self.encode(prompt)
        if len(tokens) > 160:
            raise ValueError("Please shorten your question to fit 160 input tokens including the prompt.")
        return self.generate_tokens(tokens, passes=passes, limit=limit, rows=None, use_chat_overlay=False)

    @torch.inference_mode()
    def answer_spec(self, question: str, passes: int = 1, limit: int = 96) -> dict:
        prompt = f"User: {question}\nReason step by step.\nAssistant:"
        tokens = self.encode(prompt)
        if len(tokens) > 160:
            raise ValueError("Please shorten your question to fit 160 input tokens including the prompt.")
        return self.generate_tokens_spec(
            tokens, self._get_reason_draft(), passes=passes, limit=limit, rows=None,
            use_chat_overlay=False, reuse_kv=False, repeat_guard=False,
        )

    @torch.inference_mode()
    def answer_chat(self, question: str, rows=None, passes: int = 1, limit: int = 64, prompt: str | None = None) -> dict:
        txt = prompt if prompt is not None else f"User: {question.strip()}\nAssistant:"
        tokens = self.encode(txt)
        if len(tokens) > self.max_seq - limit:
            raise ValueError("Please shorten your question.")
        res = self.generate_tokens(tokens, passes=passes, limit=limit, rows=rows, use_chat_overlay=False)
        res["mode"] = "chat"
        return res

    @torch.inference_mode()
    def answer_chat_spec(
        self,
        question: str,
        rows=None,
        proposals_path: str | Path | None = None,
        passes: int = 1,
        limit: int = 64,
        prompt: str | None = None,
    ) -> dict:
        txt = prompt if prompt is not None else f"User: {question.strip()}\nAssistant:"
        tokens = self.encode(txt)
        if len(tokens) > self.max_seq - limit:
            raise ValueError("Please shorten your question.")
        drafter = self._get_chat_draft(proposals_path)
        res = self.generate_tokens_spec(
            tokens, drafter, passes=passes, limit=limit, rows=rows,
            use_chat_overlay=False, reuse_kv=False, repeat_guard=False,
        )
        res["mode"] = "chat"
        return res

    @torch.inference_mode()
    def answer_mt_chat_spec(
        self,
        prompt: str,
        history=(),
        passes: int = 1,
        limit: int = 64,
        max_prompt_tokens: int = 384,
        reuse_kv: bool = True,
        serial: bool = False,
    ) -> dict:
        """Multi-turn AlphaEdit v4/v4.1 Chat with O(1) incremental KV prefix reuse & verified speculation."""
        if self._v4_edit is None:
            raise RuntimeError("Call load_weight_edit_v4(path) before answer_mt_chat_spec().")
        prompt_ids, hist_seen, hist_total, _ = pack_multi_turn(
            prompt, history, self.encode, max_prompt_tokens=max_prompt_tokens, mode="chat"
        )
        drafter = None if serial else self._v4_edit.drafter
        res = self.generate_tokens_spec(
            prompt_ids,
            drafter,
            passes=passes,
            limit=limit,
            rows=self._v4_edit,
            use_chat_overlay=True,
            reuse_kv=reuse_kv,
            repeat_guard=True,
        )
        res["text"] = res["text"].strip()
        res["mode"] = "chat"
        res["source"] = "rattle-v3-alphaedit-v4"
        res["history_seen"] = hist_seen
        res["history_total"] = hist_total
        res["edit_sha256"] = self._v4_edit.sha256
        res["chat_head"] = self._v4_edit.meta.get("version", "v21-mt-alphaedit-v4")
        return res

    @torch.inference_mode()
    def answer_auto(
        self,
        prompt: str,
        history=(),
        passes: int = 1,
        mode: str = "auto",
        reuse_kv: bool = True,
    ) -> dict:
        """Unified drop-in Auto/Chat/Reasoning router using hardened route_v3 + single-model overlay isolation."""
        chosen = route_v3(prompt) if mode == "auto" else mode
        if chosen == "reason":
            res = self.answer_spec(prompt, passes=passes, limit=96)
            res["mode"] = "reason"
            return res
        if self._v4_edit is not None:
            return self.answer_mt_chat_spec(prompt, history=history, passes=passes, limit=64, reuse_kv=reuse_kv)
        return self.answer_chat_spec(prompt, passes=passes, limit=64)


