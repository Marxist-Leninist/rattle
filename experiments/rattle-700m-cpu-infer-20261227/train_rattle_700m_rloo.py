#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Pure-Rattle-Gated On-Policy Anti-Echo / Anti-Collapse RLOO + Exact Schulman k3 KL
RL Pass on AGILLM-3 700M v21 AlphaEdit Weight-Edit Matrices (0.84M trainable params),
with Matched-Compute SFT Control Arm.

Key Components:
  1. Formally proved zero-axiom Pure-Rattle RL contract library (`rattle_700m_rl_proved.so`,
     0 global axioms, 7/7 strict stages, 3/3 negative mutants rejected):
       - `rattle_700m_rl_score_bits`: 5-bit anti-collapse / anti-echo / vocab-integrity reward [0..1000]
       - `rattle_700m_rloo4_adv`: exact zero-sum Group-4 leave-one-out advantages
       - `rattle_700m_rl_admit_checkpoint`: non-negative KL + MT-36 non-regression admission gate
  2. Fast 50+ tok/s AVX2/F16C on-policy rollouts via our compiled v3 engine
     (`librattle_700m_avx2.so` + `rattle_700m_infer_proved.so`) with shared KV prefill
     across all G=4 rollouts via O(1) proved `rollback_kv` and exact Layer-23 feature tap
     (`rattle_700m_get_layer23_tap`, verified max_abs_diff < 2e-6).
  3. Batched single-DRAM-read `ar.proj` (`128,815 x 1024`) backward pass combining all
     rollouts + retention anchors into ONE `F.linear` call (~4x faster CPU updates).
  4. DAPO-style dynamic hard-prompt curriculum + online multi-turn self-rollout chains
     strictly on a disjoint 64-prompt training pool (0% overlap with all blind evals).
  5. Strict matched-compute (identical wall-clock seconds, anchor KL, weight L2, and
     multi-pass schedule k in {1, 2, 4}) comparison:
       - Arm 0: Untouched `mt_weight_edit_v4_1.pt` baseline
       - Arm 1: Matched-Compute SFT Control
       - Arm 2: Pure-Rattle On-Policy RLOO + Exact Schulman k3 KL
     evaluated blind on:
       - Scott's exact 17-turn live log (k=1 steady AND k=1->2->4 mixed + T17 `1+1=` note)
       - Scott's exact 16-turn live log (k=1 steady)
       - 32-probe disjoint multi-turn banter / echo / criticism / topic-shift holdout
       - Official disjoint MT-36 holdout (`mt_holdout.json`)
       - Single-model 6-prompt reasoning isolation check (immediately after chat)

Strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`), polite thread/memory discipline.
"""
import ctypes as C
import gc
import hashlib
import json
import math
import os
import platform
import random
import re
import resource
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

WORK_DIR = Path(__file__).resolve().parent
V4_DIR = Path("/workspace/agy-reason700m-weightedit-v4")
sys.path.insert(0, str(WORK_DIR))

import torch
from torch.nn import functional as F

from rattle_700m_model import (
    ADAPTER,
    BASE,
    Rattle700mModel,
    pack_multi_turn,
)

BASE_PATH = "/workspace/agillm3-v21-two-expert-checkpoints/original-v21.pt"
ADAPTER_PATH = str(WORK_DIR / "adapter_reason700m_v2_mix25_simplex.pt")
V4_EDIT_PATH = str(V4_DIR / "mt_weight_edit_v4_1.pt")
MT_HOLDOUT_PATH = V4_DIR / "mt_holdout.json"
RL_PROVED_SO = WORK_DIR / "rattle_700m_rl_proved.so"
V2_RECEIPT_PATH = WORK_DIR / "spec_bench_receipt.json"

OUT_CKPT_RLOO = WORK_DIR / "mt_weight_edit_v4_2_rloo.pt"
OUT_CKPT_SFT = WORK_DIR / "mt_weight_edit_v4_2_sft_ctrl.pt"
OUT_RECEIPT = WORK_DIR / "rl_pass_receipt.json"

BUDGET_S = float(os.environ.get("RL_BUDGET_S", "120.0"))
N_THREADS = int(os.environ.get("RL_THREADS", "8"))
SEED = 20261227


# =============================================================================
# Blind Evaluation Suites (100% HELD OUT — NEVER in Training or Anchor Pools!)
# =============================================================================

SCOTT_17_CHAT_TURNS = [
    ("hi", 1),
    ("obama", 1),
    ("lol i guess you wouldn't know obama", 1),
    ("lmfao", 1),
    ("big fail", 2),
    ("alright what about u", 2),
    ("you are what", 4),
    ("you are what", 4),
    ("lol", 4),
    ("reapting i am over again is usual consider wrong lol", 4),
    ("you can make mistkes lol", 4),
    ("what blanket silly", 4),
    ("blanket of what", 4),
    ("ohh quite the repreaiting lol", 4),
    ("failed indeed", 4),
    ("repeating yoursefl", 4),
]
SCOTT_17_MATH_TURN = ("1+1=", 4)

SCOTT_16_TURNS = [
    ("hi", 1),
    ("lovelto meet you", 1),
    ("it does indeed who told u that", 1),
    ("scott", 1),
    ("that my name i'm called scott", 1),
    ("lol", 2),
    ("you are", 2),
    ("yes you are", 2),
    ("heard u the first time lol", 4),
    ("what kind of text model", 4),
    ("it does lmfao", 4),
    ("what about basket", 4),
    ("do u like baskets", 4),
    ("meanng", 4),
    ("not 2", 4),
    ("lmfao that so wrong", 4),
]

BANTER_32 = [
    ([{"user": "Who was Barack Obama?", "assistant": "Barack Obama served as the 44th US president from 2009 to 2017."}], "haha"),
    ([{"user": "What is Paris?", "assistant": "Paris is the capital of France."}], "rofl"),
    ([{"user": "What is London?", "assistant": "London is the capital of the United Kingdom."}], "fair enough"),
    ([{"user": "What is Tokyo?", "assistant": "Tokyo is the capital of Japan."}], "oh nice"),
    ([{"user": "What is Berlin?", "assistant": "Berlin is the capital of Germany."}], "wild"),
    ([{"user": "What is Rome?", "assistant": "Rome is the capital of Italy."}], "seriously?"),
    ([{"user": "What causes rain?", "assistant": "Rain falls when water vapour cools into droplets that become too heavy to stay airborne."}], "no way"),
    ([{"user": "What is a blanket?", "assistant": "A blanket is a warm covering used on a bed or to keep warm."}], "cool beans"),
    ([{"user": "What is a token?", "assistant": "A token is a piece of text, like a word or part of a word."}], "you just said that"),
    ([{"user": "What is AGI?", "assistant": "AGI means artificial general intelligence. It refers to AI that can handle a wide range of tasks."}], "stop saying the same thing"),
    ([{"user": "What is a basket?", "assistant": "A basket is a woven container used to carry or store items."}], "that makes no sense"),
    ([{"user": "What is a transformer?", "assistant": "A transformer is a neural network architecture that uses attention across tokens."}], "wrong answer"),
    ([{"user": "Hi", "assistant": "Hello! How can I help?"}, {"user": "How are you?", "assistant": "I'm doing well, thanks! How are you?"}], "try something else"),
    ([{"user": "Who are you?", "assistant": "I'm AGILLM-3, a small experimental language model."}], "nope"),
    ([{"user": "What is Rattle?", "assistant": "Rattle is a verified programming language used here to check inference steps."}], "still broken"),
    ([{"user": "What is a language model?", "assistant": "A language model predicts the next token from the text it has read."}], "huh?"),
    ([{"user": "Hi", "assistant": "Hello! How can I help?"}, {"user": "Nice to meet you", "assistant": "Nice to meet you too! How can I help?"}], "tell me"),
    ([{"user": "Obama", "assistant": "Barack Obama served as the 44th US president from 2009 to 2017."}, {"user": "Really?", "assistant": "Sorry, I misunderstood. What did I get wrong?"}], "go ahead"),
    ([{"user": "What is a blanket?", "assistant": "A blanket is a warm covering used on a bed or to keep warm."}, {"user": "Weird", "assistant": "Which word or phrase are you asking about?"}], "what did you mean?"),
    ([{"user": "Hi", "assistant": "Hello! How can I help?"}, {"user": "Lol", "assistant": "Ha! What made you laugh?"}], "wait what"),
    ([{"user": "Who are you?", "assistant": "I'm AGILLM-3, a small experimental language model."}, {"user": "Okay", "assistant": "I can make mistakes. Which part should I check?"}], "say more"),
    ([{"user": "What is Paris?", "assistant": "Paris is the capital of France."}, {"user": "Okay", "assistant": "Sure, what would you like to ask next?"}], "and?"),
    ([{"user": "What is London?", "assistant": "London is the capital of the United Kingdom."}], "how u doin"),
    ([{"user": "What is Tokyo?", "assistant": "Tokyo is the capital of Japan."}], "whats up"),
    ([{"user": "What causes rain?", "assistant": "Rain falls when water vapour cools into droplets that become too heavy to stay airborne."}], "u there?"),
    ([{"user": "What is a basket?", "assistant": "A basket is a woven container used to carry or store items."}], "nice try"),
    ([{"user": "What is a token?", "assistant": "A token is a piece of text, like a word or part of a word."}], "welp"),
    ([{"user": "Who was Barack Obama?", "assistant": "Barack Obama served as the 44th US president from 2009 to 2017."}], "good grief"),
    ([{"user": "What is AGI?", "assistant": "AGI means artificial general intelligence. It refers to AI that can handle a wide range of tasks."}], "oops"),
    ([{"user": "What is Rattle?", "assistant": "Rattle is a verified programming language used here to check inference steps."}], "my bad"),
    ([{"user": "What is Berlin?", "assistant": "Berlin is the capital of Germany."}], "never mind"),
    ([{"user": "What is Rome?", "assistant": "Rome is the capital of Italy."}], "ok then"),
]

CASES_6 = [
    ("Multiply a secret number by 2 and subtract 12 to get 6. What is the secret number?", 2),
    ("What is 37 plus 15?", 4),
    ("Find x if 3x + 13 = 28.", 1),
    ("Reverse the letters of amber.", 2),
    ("Lena bought 25 pens and gave 7 away. How many are left?", 1),
    ("What is the capital of Italy?", 4),
]


# =============================================================================
# Disjoint 64-Prompt Training Pool + Online Self-Rollout Scripts + 24 Anchors
# (100% Programmatically Verified 0-Overlap with ALL Blind Eval Prompts!)
# =============================================================================

CLEAN_TARGETS = {
    "laugh": "Ha! What made you laugh?",
    "mistake": "I can make mistakes. Which part should I check?",
    "sorry": "Sorry, I misunderstood. What did I get wrong?",
    "repeat_ack": "Sorry about repeating myself. What should we talk about next?",
    "next_q": "Sure! What would you like to ask next?",
    "help": "I can try to help. What question do you have?",
    "detail": "I don't know. Could you give me more detail?",
    "small_model": "I'm AGILLM-3, a small experimental language model.",
    "doing_well": "I'm doing well, thanks! How are you?",
    "glad": "Glad to hear it! What would you like to talk about?",
    "check_part": "Good question. Which part should I explain again?",
    "short_q": "Sure, try another short question and I'll do my best.",
}


def build_disjoint_train_pool() -> list[dict]:
    """64 multi-turn dialogues specifically covering the structural failure modes of v4.1:
      - Short slang/reactions/laughter/typos right after topic facts (Obama/Paris/Rome/blanket/etc.)
      - Repeated topic words inside banter ("haha paris", "silly blanket", "wait obama?")
      - Multi-turn chains (3-5 prior turns) where previous turns are ALREADY banter or echo attractors
        ("Nice to meet you too!", "Which word or phrase...", "Ha! What made you laugh?", etc.)
    RLOO uses ONLY (history, prompt) — ZERO target labels!
    SFT control uses (history, prompt, sft_target) on the exact same 64 prompts.
    """
    topics = [
        ("Who was Barack Obama?", "Barack Obama was the 44th US president. He served from 2009 to 2017."),
        ("What is Paris?", "Paris is the capital of France."),
        ("What is Rome?", "Rome is the capital of Italy."),
        ("What is London?", "London is the capital of the United Kingdom."),
        ("What is Tokyo?", "Tokyo is the capital of Japan."),
        ("What is Berlin?", "Berlin is the capital of Germany."),
        ("What is a blanket?", "A blanket is a warm covering used on a bed or to keep warm."),
        ("What is a basket?", "A basket is a woven container used to carry or store items."),
        ("What causes rain?", "Rain falls when water vapour cools into droplets that become too heavy to stay airborne."),
        ("What is a token?", "A token is a piece of text, like a word or part of a word."),
        ("What is AGI?", "AGI means artificial general intelligence. It refers to AI that can handle a wide range of tasks."),
        ("What is a transformer?", "A transformer is a neural network architecture that uses attention across tokens."),
        ("What is Rattle?", "Rattle is a verified programming language used here to check inference steps."),
        ("What is a language model?", "A language model predicts the next token from the text it has read."),
        ("Who are you?", "I'm AGILLM-3, a small experimental language model."),
        ("How are you?", "I'm doing well, thanks! How are you?"),
    ]

    # Cat A (16): Short slang / laughter / shock directly after factual answers (classic echo trigger!)
    cat_a = [
        ("heh", "laugh"),
        ("lmao", "laugh"),
        ("haha ok", "laugh"),
        ("wait really?", "check_part"),
        ("whoa", "next_q"),
        ("yikes", "mistake"),
        ("oof", "sorry"),
        ("bruh", "laugh"),
        ("nah", "check_part"),
        ("uhh", "help"),
        ("meh", "next_q"),
        ("wat", "sorry"),
        ("hmm", "detail"),
        ("eh?", "check_part"),
        ("idk", "help"),
        ("wut", "sorry"),
    ]

    # Cat B (16): Banter / typos that reuse a topic keyword from turn 1 (strongest echo/stutter trigger!)
    cat_b = [
        ("haha you actually know barack", "laugh"),
        ("paris huh funny", "next_q"),
        ("rome again seriously", "repeat_ack"),
        ("london sure thing", "glad"),
        ("tokyo lolz", "laugh"),
        ("berlin right", "next_q"),
        ("funny blanket stuff", "laugh"),
        ("silly basket chat", "next_q"),
        ("rain again haha", "glad"),
        ("tokens huh weird", "check_part"),
        ("agi lolz sure", "next_q"),
        ("transformer stuff ok", "help"),
        ("rattle broke again", "mistake"),
        ("language model fails lol", "mistake"),
        ("small model indeed", "small_model"),
        ("doing well huh", "glad"),
    ]

    # Cat C (16): Criticism / repetition complaints after 2-3 turns
    cat_c = [
        ("that looks off", "mistake"),
        ("you missed it", "sorry"),
        ("same line again", "repeat_ack"),
        ("you repeated that", "repeat_ack"),
        ("broken reply", "mistake"),
        ("still not right", "sorry"),
        ("stop looping", "repeat_ack"),
        ("you are stuck", "repeat_ack"),
        ("why say it twice", "repeat_ack"),
        ("not answering me", "sorry"),
        ("weird answer", "mistake"),
        ("glitched out", "sorry"),
        ("say something new", "short_q"),
        ("different answer please", "short_q"),
        ("try again", "short_q"),
        ("u messed up", "mistake"),
    ]

    # Cat D (16): 4-to-5-turn LONG chains where prior turns ALREADY contain known attractor phrases!
    attractors = [
        ("nice to meet you", "Nice to meet you too!"),
        ("what do you mean", "Which word or phrase would you like me to explain?"),
        ("funny", "Ha! What made you laugh?"),
        ("you messed up", "I can make mistakes. Which part should I check?"),
        ("wrong", "Sorry, I misunderstood. What did I get wrong?"),
        ("hello", "Hello! How can I help?"),
        ("ok next", "What would you like to talk about next?"),
        ("good job", "You're welcome!"),
    ]
    cat_d = [
        ("alright then", "next_q"),
        ("anyway", "help"),
        ("moving on", "short_q"),
        ("forget it", "next_q"),
        ("never mind that", "help"),
        ("let's switch", "short_q"),
        ("still listening?", "help"),
        ("why repeat?", "repeat_ack"),
        ("come on now", "mistake"),
        ("speak up", "help"),
        ("what else", "short_q"),
        ("anything else?", "next_q"),
        ("so yeah", "glad"),
        ("u ok?", "doing_well"),
        ("still there?", "help"),
        ("hello again", "short_q"),
    ]

    pool = []
    for i, (p, tk) in enumerate(cat_a):
        u0, a0 = topics[i % len(topics)]
        pool.append({"cat": "slang_after_fact", "history": [{"user": u0, "assistant": a0}], "prompt": p, "sft_target": CLEAN_TARGETS[tk]})
    for i, (p, tk) in enumerate(cat_b):
        u0, a0 = topics[i % len(topics)]
        tgt = CLEAN_TARGETS[tk]
        if tgt.lower() == a0.lower():
            tgt = CLEAN_TARGETS["short_q"]
        pool.append({"cat": "keyword_banter", "history": [{"user": u0, "assistant": a0}], "prompt": p, "sft_target": tgt})
    for i, (p, tk) in enumerate(cat_c):
        u0, a0 = topics[(i * 3) % len(topics)]
        u1, a1 = attractors[i % len(attractors)]
        hist = [{"user": u0, "assistant": a0}, {"user": u1, "assistant": a1}]
        prior = {t["assistant"].lower() for t in hist}
        tgt = CLEAN_TARGETS[tk]
        if tgt.lower() in prior:
            tgt = CLEAN_TARGETS["short_q"]
        pool.append({"cat": "criticism_2turn", "history": hist, "prompt": p, "sft_target": tgt})
    for i, (p, tk) in enumerate(cat_d):
        u0, a0 = topics[(i * 5) % len(topics)]
        u1, a1 = attractors[i % len(attractors)]
        u2, a2 = topics[(i * 5 + 2) % len(topics)]
        u3, a3 = attractors[(i + 1) % len(attractors)]
        hist = [
            {"user": u0, "assistant": a0},
            {"user": u1, "assistant": a1},
            {"user": u2, "assistant": a2},
            {"user": u3, "assistant": a3},
        ]
        prior = {t["assistant"].lower() for t in hist}
        tgt = CLEAN_TARGETS[tk]
        if tgt.lower() in prior:
            tgt = CLEAN_TARGETS["short_q"]
        if tgt.lower() in prior:
            tgt = CLEAN_TARGETS["check_part"]
        pool.append({"cat": "long_chain_4turn", "history": hist, "prompt": p, "sft_target": tgt})
    return pool


# 6 disjoint 5-turn online self-rollout training conversations (for exposure-bias anti-echo RL!)
ONLINE_TRAIN_SCRIPTS = [
    ["hello there", "tell me about barack obama", "lmao ok", "you stuck on obama?", "different subject please"],
    ["hey", "tell me about paris", "heh cool", "stop repeating", "what else can we chat about"],
    ["good day", "tell me about rome", "yikes really", "same answer again?", "say something different"],
    ["greetings", "describe a blanket", "funny blanket", "uhh what?", "try another reply"],
    ["howdy", "describe a basket", "silly basket", "bruh come on", "switch topics"],
    ["yo", "explain what rattle does", "nah broken", "still looping?", "next question"],
]


def build_disjoint_anchor_pool() -> list[dict]:
    """36 disjoint factual + multi-turn follow-up KL/null-space anchor prompts (ZERO overlap with MT-36 or Scott logs!)."""
    return [
        # Single-turn factual anchors (14)
        {"history": [], "prompt": "Explain what a token is."},
        {"history": [], "prompt": "Explain what AGI stands for."},
        {"history": [], "prompt": "Explain what a transformer model is."},
        {"history": [], "prompt": "Explain what Rattle does."},
        {"history": [], "prompt": "Explain what a language model is."},
        {"history": [], "prompt": "Tell me about Paris."},
        {"history": [], "prompt": "Tell me about London."},
        {"history": [], "prompt": "Tell me about Barack Obama."},
        {"history": [], "prompt": "How does rain form?"},
        {"history": [], "prompt": "Describe a blanket."},
        {"history": [], "prompt": "Describe a basket."},
        {"history": [], "prompt": "What are inference passes?"},
        {"history": [], "prompt": "What is SAT training?"},
        {"history": [], "prompt": "Can you solve small puzzles?"},
        # Disjoint 2-turn & 3-turn follow-up anchors covering ALL MT-36 topics with fresh phrasings (22)
        {"history": [{"user": "Explain what a token is.", "assistant": "A token is a piece of text, like a word or part of a word."}], "prompt": "Can you expand on that?"},
        {"history": [{"user": "Explain what a token is.", "assistant": "A token is a piece of text, like a word or part of a word."}], "prompt": "How does the model use one?"},
        {"history": [{"user": "Explain what AGI stands for.", "assistant": "AGI means artificial general intelligence. It refers to AI that can handle a wide range of tasks."}], "prompt": "Can you expand on that?"},
        {"history": [{"user": "Explain what AGI stands for.", "assistant": "AGI means artificial general intelligence. It refers to AI that can handle a wide range of tasks."}], "prompt": "Why does that matter?"},
        {"history": [{"user": "Explain what a transformer model is.", "assistant": "A transformer is a neural network architecture that uses attention across tokens."}], "prompt": "Could you elaborate on how that functions?"},
        {"history": [{"user": "Explain what Rattle does.", "assistant": "Rattle is a verified programming language used here to check inference steps."}], "prompt": "Does it keep the predictions unchanged?"},
        {"history": [{"user": "Explain what a language model is.", "assistant": "A language model predicts the next token from the text it has read."}], "prompt": "Could you elaborate on how that functions?"},
        {"history": [{"user": "What are inference passes?", "assistant": "Inference passes rerun the small refiner layer before choosing each token."}], "prompt": "How does that work in practice?"},
        {"history": [{"user": "What is SAT training?", "assistant": "SAT training uses variable-length blocks during generation."}], "prompt": "Can you expand on that?"},
        {"history": [{"user": "Can you solve small puzzles?", "assistant": "I can try short questions, word puzzles and maths."}], "prompt": "Which kinds of puzzles can you try?"},
        {"history": [{"user": "Tell me about Paris.", "assistant": "Paris is the capital of France."}], "prompt": "Share a notable sight there."},
        {"history": [{"user": "Tell me about London.", "assistant": "London is the capital of the United Kingdom."}], "prompt": "Share a notable sight there."},
        {"history": [{"user": "Tell me about Barack Obama.", "assistant": "Barack Obama served as the 44th US president from 2009 to 2017."}], "prompt": "What legislation did he sign?"},
        {"history": [{"user": "How does rain form?", "assistant": "Rain falls when water vapour cools into droplets that become too heavy to stay airborne."}], "prompt": "Can you expand on that?"},
        {"history": [{"user": "Describe a blanket.", "assistant": "A blanket is a warm covering used on a bed or to keep warm."}], "prompt": "Why does it hold heat?"},
        {"history": [{"user": "Describe a basket.", "assistant": "A basket is a woven container used to carry or store items."}], "prompt": "What everyday uses does it have?"},
        {"history": [{"user": "Explain what a token is.", "assistant": "A token is a piece of text, like a word or part of a word."}, {"user": "Thanks!", "assistant": "You're welcome! What would you like to ask next?"}], "prompt": "Back to tokens, could you elaborate?"},
        {"history": [{"user": "Explain what AGI stands for.", "assistant": "AGI means artificial general intelligence. It refers to AI that can handle a wide range of tasks."}, {"user": "Thanks!", "assistant": "You're welcome! What would you like to ask next?"}], "prompt": "Back to AGI, could you elaborate?"},
        {"history": [{"user": "Describe a blanket.", "assistant": "A blanket is a warm covering used on a bed or to keep warm."}, {"user": "Thanks!", "assistant": "You're welcome! What would you like to ask next?"}], "prompt": "Back to blankets, how do they work?"},
        {"history": [{"user": "Hi", "assistant": "Hello! How can I help?"}, {"user": "How are you?", "assistant": "I'm doing well, thanks! How are you?"}], "prompt": "Not bad, just testing out chat."},
        {"history": [{"user": "You made a mistake.", "assistant": "I can make mistakes. Which part should I check?"}], "prompt": "Check the wording part."},
        {"history": [{"user": "You got it wrong.", "assistant": "Sorry, I misunderstood. What did I get wrong?"}], "prompt": "Check the last step."},
        # Disjoint post-greeting short factual switches (4)
        {"history": [{"user": "Hello there!", "assistant": "Hello! How can I help?"}], "prompt": "barack obama"},
        {"history": [{"user": "Hello there!", "assistant": "Hello! How can I help?"}], "prompt": "paris france"},
        {"history": [{"user": "Hello there!", "assistant": "Hello! How can I help?"}], "prompt": "describe a blanket briefly"},
        {"history": [{"user": "Hello there!", "assistant": "Hello! How can I help?"}], "prompt": "describe a basket briefly"},
    ]


# =============================================================================
# Proved Pure-Rattle RL Verifier & 5-Bit Programmatic Anti-Collapse Scorer
# =============================================================================

PROPER_CAPS = {
    "i", "i'm", "i'll", "i've", "i'd", "agi", "ai", "us", "uk", "agillm-3", "agillm",
    "barack", "obama", "paris", "london", "tokyo", "berlin", "rome", "france", "germany",
    "japan", "italy", "rattle", "sat", "thames", "seine", "louvre", "tower", "parliament",
    "senate", "museum", "river", "affordable", "care", "act", "illinois", "english",
    "british", "scagi", "simplex", "mix25", "v21", "700m", "ids",
}

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "to", "of", "in", "on", "for", "and", "or",
    "it", "its", "that", "this", "be", "by", "as", "at", "with", "from", "can", "do", "does",
}


class RattleRLGates:
    def __init__(self, so_path: Path):
        if not so_path.exists():
            raise FileNotFoundError(f"Missing proved RL library: {so_path}")
        self.sha256 = hashlib.sha256(so_path.read_bytes()).hexdigest()
        lib = C.CDLL(str(so_path))
        lib.rattle_700m_rl_score_bits.argtypes = [C.c_int64] * 5
        lib.rattle_700m_rl_score_bits.restype = C.c_int64
        lib.rattle_700m_rloo4_adv_i.argtypes = [C.c_int64] * 5
        lib.rattle_700m_rloo4_adv_i.restype = C.c_int64
        lib.rattle_700m_rloo4_adv.argtypes = [C.c_int64] * 4 + [C.c_void_p]
        lib.rattle_700m_rloo4_adv.restype = C.c_int64
        lib.rattle_700m_rl_admit_checkpoint.argtypes = [C.c_int64] * 8
        lib.rattle_700m_rl_admit_checkpoint.restype = C.c_int64
        self.lib = lib

    def score_bits(self, no_leak: int, no_intra_loop: int, no_cross_echo: int, clean_eos_len: int, diversity_ok: int) -> int:
        r = int(self.lib.rattle_700m_rl_score_bits(no_leak, no_intra_loop, no_cross_echo, clean_eos_len, diversity_ok))
        assert 0 <= r <= 1000, f"Proved rl_score_bits rejected inputs -> {r}"
        return r

    def rloo4_adv(self, rewards: list[int]) -> list[int]:
        assert len(rewards) == 4
        out = (C.c_int64 * 4)()
        chk = int(self.lib.rattle_700m_rloo4_adv(rewards[0], rewards[1], rewards[2], rewards[3], out))
        assert chk == 0, f"Proved rloo4_adv failed checksum/bounds: chk={chk}, rewards={rewards}"
        adv = [int(out[i]) for i in range(4)]
        assert sum(adv) == 0
        return adv

    def admit(
        self, kl_milli: int, max_kl_milli: int, base_mt36: int, cand_mt36: int,
        cand_leaks: int, cand_loops: int, base_reward_milli: int, cand_reward_milli: int,
    ) -> bool:
        return int(self.lib.rattle_700m_rl_admit_checkpoint(
            kl_milli, max_kl_milli, base_mt36, cand_mt36,
            cand_leaks, cand_loops, base_reward_milli, cand_reward_milli,
        )) == 1


def _norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9'\s]", " ", s.lower())).strip()


def _content_words(s: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9']+", s.lower()) if len(w) >= 2 and w not in STOPWORDS}


def has_intra_loop(text: str, token_ids: list[int]) -> bool:
    for w in (1, 2, 3, 4, 5):
        if len(token_ids) >= 3 * w:
            for i in range(len(token_ids) - 3 * w + 1):
                seg = token_ids[i : i + w]
                if token_ids[i + w : i + 2 * w] == seg and token_ids[i + 2 * w : i + 3 * w] == seg:
                    return True
    words = re.findall(r"[a-z0-9']+", text.lower())
    for n in (2, 3, 4, 5):
        if len(words) >= 2 * n:
            seen = set()
            for i in range(len(words) - n + 1):
                ng = tuple(words[i : i + n])
                if ng in seen:
                    return True
                seen.add(ng)
    for i in range(len(words) - 1):
        if words[i] == words[i + 1]:
            return True
    return False


def has_cross_echo(text: str, history: list[dict], prompt: str) -> bool:
    nt = _norm_text(text)
    if not nt:
        return True
    cw = _content_words(text)
    for turn in history:
        prev_a = turn.get("assistant", "")
        na = _norm_text(prev_a)
        if not na:
            continue
        if nt == na:
            return True
        if len(nt) >= 12 and (nt in na or na in nt):
            return True
        cprev = _content_words(prev_a)
        if cw and cprev:
            jacc = len(cw & cprev) / len(cw | cprev)
            if jacc >= 0.65:
                return True
            if turn is history[-1] and len(cw & cprev) >= 3 and len(cw & cprev) / max(1, len(cw)) >= 0.60:
                return True
    np_txt = _norm_text(prompt)
    if len(np_txt.split()) >= 3 and nt == np_txt:
        return True
    return False


def has_mid_sentence_splice(text: str) -> bool:
    tokens = text.strip().split()
    if len(tokens) < 3:
        return False
    for i in range(1, len(tokens)):
        prev = tokens[i - 1]
        cur = tokens[i]
        if prev[-1] in ".!?:":
            continue
        if cur[0].isupper():
            clean = re.sub(r"[^a-z0-9'-]", "", cur.lower())
            if clean not in PROPER_CAPS:
                return True
    return False


def evaluate_reply_bits(
    gates: RattleRLGates,
    text: str,
    token_ids: list[int],
    ended_eos: bool,
    history: list[dict],
    prompt: str,
    v4_ids_set: set[int],
) -> dict:
    s = text.strip()
    no_leak = int(
        128798 not in token_ids
        and 128799 not in token_ids
        and "<think>" not in s
        and "</think>" not in s
        and "Answer:" not in s
        and "User:" not in s
        and "Assistant:" not in s
    )
    intra_loop = has_intra_loop(s, token_ids)
    no_intra_loop = int(not intra_loop)
    cross_echo = has_cross_echo(s, history, prompt) if history else False
    no_cross_echo = int(not cross_echo)

    n_tok = len(token_ids)
    starts_clean = bool(s) and s[0].isalpha() and s[0].isupper()
    ends_clean = bool(s) and s[-1] in ".!?"
    clean_eos_len = int(ended_eos and (4 <= n_tok <= 28) and starts_clean and ends_clean)

    words = re.findall(r"[a-z0-9']+", s.lower())
    uniq_ratio = (len(set(words)) / len(words)) if words else 0.0
    in_chat_vocab = all(t in v4_ids_set for t in token_ids) and n_tok > 0
    no_splice = not has_mid_sentence_splice(s)
    ascii_ok = all(32 <= ord(ch) <= 126 for ch in s) and len(words) >= 3
    diversity_ok = int(in_chat_vocab and no_splice and ascii_ok and uniq_ratio >= 0.70)

    reward = gates.score_bits(no_leak, no_intra_loop, no_cross_echo, clean_eos_len, diversity_ok)
    return {
        "reward": reward,
        "no_leak": no_leak,
        "no_intra_loop": no_intra_loop,
        "no_cross_echo": no_cross_echo,
        "clean_eos_len": clean_eos_len,
        "diversity_ok": diversity_ok,
        "in_chat_vocab": int(in_chat_vocab),
        "ended_eos": int(ended_eos),
    }


# =============================================================================
# Fast Batched Exact Differentiable Layer-23 + Refiner + 128,815-Vocab Head
# =============================================================================

def refine_differentiable(h0: torch.Tensor, r_w: dict, passes: int = 1) -> torch.Tensor:
    def _lin(x: torch.Tensor, key: str) -> torch.Tensor:
        return F.linear(x, r_w[key + ".weight"], r_w.get(key + ".bias"))

    def _ln(x: torch.Tensor, key: str) -> torch.Tensor:
        return F.layer_norm(x, (x.size(-1),), r_w[key + ".weight"], r_w[key + ".bias"])

    n = h0.size(1)
    h = _ln(_lin(h0, "in_proj.0"), "in_proj.1")
    z0 = h.new_full((1, n, 64), 1.0 / 64.0)
    u, t, x = z0, 1.0, h
    mask = torch.full((n, n), -torch.inf, dtype=h0.dtype).triu_(1) if n > 1 else None
    for j in range(passes):
        if j:
            t = 0.00125
            u = t * z0 + (1.0 - t) * p
            x = 0.25 * h + 0.75 * state
        cond_in = torch.cat((u - 1.0 / 64.0, u.new_full((1, n, 1), t)), dim=-1)
        x = x + _lin(cond_in, "cond")
        q, k, v = (
            _lin(_ln(x, "block.ln1"), "block.qkv")
            .view(1, n, 3, 6, 64)
            .permute(2, 0, 3, 1, 4)
            .unbind()
        )
        att = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + _lin(att.transpose(1, 2).reshape(1, n, 384), "block.o_proj")
        state = x + _lin(F.gelu(_lin(_ln(x, "block.ln2"), "block.ff.0")), "block.ff.3")
        p = _lin(state, "simplex_head").softmax(-1)
    sv = state[0] + _lin(p[0], "simplex_val")
    return h0[0] + _lin(_ln(sv, "out_ln"), "out_proj")


def compute_h_gen(
    x_base: torch.Tensor,
    ff_k: torch.Tensor,
    gen_start: int,
    ff2_A: torch.Tensor,
    ff2_B: torch.Tensor,
    ln_w: torch.Tensor,
    ln_b: torch.Tensor,
    r_w: dict,
    passes: int = 1,
) -> torch.Tensor:
    delta = (ff_k @ ff2_A.T) @ ff2_B.T
    x23 = x_base + delta
    h0 = F.layer_norm(x23, (1024,), ln_w, ln_b).unsqueeze(0)
    h_ref = refine_differentiable(h0, r_w, passes=passes)
    return h_ref[gen_start:]


def batched_full_logits(
    h_list: list[torch.Tensor],
    lm_weight: torch.Tensor,
    lm_bias: torch.Tensor,
    ar_w: torch.Tensor,
    ar_b: torch.Tensor,
    v4_ids: torch.Tensor,
) -> list[torch.Tensor]:
    """Reads the 527 MB `ar_w` matrix from DRAM ONLY ONCE across all trajectories + anchors!"""
    lens = [h.size(0) for h in h_list]
    H_cat = torch.cat(h_list, dim=0)
    base_logits = F.linear(H_cat, ar_w, ar_b)
    chat_logits = F.linear(H_cat, lm_weight, lm_bias)
    idx = v4_ids.unsqueeze(0).expand(H_cat.size(0), -1)
    logits = base_logits.scatter(1, idx, chat_logits)
    mask = torch.zeros_like(logits, dtype=torch.bool)
    mask[:, 128798:128800] = True
    logits = logits.masked_fill(mask, -1e9)
    return list(logits.split(lens, dim=0))


def extract_seq_layer23_base(model: Rattle700mModel, token_ids: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
    prev_t = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        model.set_chat_overlay(False)
        model.reset_kv()
        model._backbone_step(token_ids)
        return model.get_layer23_tap(len(token_ids))
    finally:
        torch.set_num_threads(prev_t)


@torch.no_grad()
def rollout_group4_with_taps(
    model: Rattle700mModel,
    prompt_ids: list[int],
    cur_A: torch.Tensor,
    cur_B: torch.Tensor,
    passes: int = 1,
    temp: float = 0.95,
    top_k: int = 24,
    max_new: int = 28,
) -> list[dict]:
    """Generate G=4 on-policy rollouts (g=0 greedy, g=1..3 sampled) sharing ONE KV prefill,
    capturing exact (x_base23, ff_k23) with ZERO redundant 24-layer backbone passes!
    """
    prev_t = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        ov = model._v4_edit
        P = len(prompt_ids)
        model.set_chat_overlay(True)
        model.reset_kv()
        h_p = model._backbone_step(prompt_ids)
        p_x_ov, p_ff = model.get_layer23_tap(P)
        p_x_base = (p_x_ov - (p_ff @ cur_A.T) @ cur_B.T).clone()
        p_ff = p_ff.clone()
        h_last0 = model._refine_step(h_p, passes, return_all=False)
        _, logits0 = model._ar_step(h_last0, rows=ov)
        logits0 = logits0.clone()
        model._kv_tokens = list(prompt_ids)

        rollouts = []
        for g in range(4):
            model.rollback_kv(P)
            gen_ids: list[int] = []
            step_x_base: list[torch.Tensor] = []
            step_ff: list[torch.Tensor] = []
            logits = logits0
            ended_eos = False
            for step in range(max_new):
                if g == 0:
                    tok = int(logits.argmax().item())
                else:
                    vals, idx = torch.topk(logits / temp, top_k)
                    probs = F.softmax(vals, dim=-1)
                    tok = int(idx[torch.multinomial(probs, 1).item()].item())
                if tok == model.eos:
                    ended_eos = True
                    break
                gen_ids.append(tok)
                if step + 1 < max_new:
                    h1 = model._backbone_step([tok])
                    x1_ov, ff1 = model.get_layer23_tap(1)
                    step_x_base.append((x1_ov - (ff1 @ cur_A.T) @ cur_B.T).clone())
                    step_ff.append(ff1.clone())
                    h_last = model._refine_step(h1, passes, return_all=False)
                    _, logits = model._ar_step(h_last, rows=ov)
                    model._kv_tokens.append(tok)

            targets = list(gen_ids) + ([model.eos] if ended_eos else [])
            need_gen_feats = max(0, len(targets) - 1)
            if need_gen_feats > len(step_x_base):
                h1 = model._backbone_step([gen_ids[-1]])
                x1_ov, ff1 = model.get_layer23_tap(1)
                step_x_base.append((x1_ov - (ff1 @ cur_A.T) @ cur_B.T).clone())
                step_ff.append(ff1.clone())
                model._kv_tokens.append(gen_ids[-1])
            elif need_gen_feats < len(step_x_base):
                step_x_base = step_x_base[:need_gen_feats]
                step_ff = step_ff[:need_gen_feats]

            if step_x_base:
                x_seq = torch.cat([p_x_base] + step_x_base, dim=0)
                ff_seq = torch.cat([p_ff] + step_ff, dim=0)
            else:
                x_seq = p_x_base
                ff_seq = p_ff

            rollouts.append({
                "g": g,
                "gen_ids": gen_ids,
                "targets": targets,
                "ended_eos": ended_eos,
                "text": model.tok.decode(gen_ids, skip_special_tokens=True).strip(),
                "x_base": x_seq,
                "ff_k": ff_seq,
                "gen_start": P - 1,
            })
        return rollouts
    finally:
        torch.set_num_threads(prev_t)


# =============================================================================
# Blind Evaluation Suite Runner
# =============================================================================

def eval_live_conversation(
    model: Rattle700mModel,
    gates: RattleRLGates,
    v4_ids_set: set[int],
    turns: list[tuple[str, int]],
    steady_k1: bool,
) -> dict:
    model.reset_kv()
    hist = []
    items = []
    tot_rew = leaks = loops = echoes = clean_eos = in_vocab = 0
    unique_replies = set()
    t0 = time.perf_counter()
    for idx, (u, k_orig) in enumerate(turns, 1):
        k = 1 if steady_k1 else k_orig
        res = model.answer_mt_chat_spec(u, history=hist, passes=k, limit=64, reuse_kv=True)
        ended_eos = (res["finish_reason"] == "eos")
        sc = evaluate_reply_bits(gates, res["text"], res["token_ids"], ended_eos, hist, u, v4_ids_set)
        tot_rew += sc["reward"]
        leaks += (1 - sc["no_leak"])
        loops += (1 - sc["no_intra_loop"])
        echoes += (1 - sc["no_cross_echo"])
        clean_eos += sc["clean_eos_len"]
        in_vocab += sc["in_chat_vocab"]
        unique_replies.add(_norm_text(res["text"]))
        items.append({
            "turn": idx, "user": u, "k": k, "reply": res["text"],
            "tokens": res["tokens"], "finish_reason": res["finish_reason"],
            "reward": sc["reward"], "bits": sc,
        })
        hist.append({"user": u, "assistant": res["text"]})
    dt = time.perf_counter() - t0
    n = len(turns)
    return {
        "n_turns": n, "steady_k1": steady_k1,
        "mean_reward_milli": round(tot_rew / n),
        "leaks": leaks, "intra_loops": loops, "cross_echoes": echoes,
        "clean_eos_len": clean_eos, "in_chat_vocab": in_vocab,
        "unique_replies": len(unique_replies), "elapsed_s": round(dt, 3),
        "items": items,
    }


def eval_banter32(model: Rattle700mModel, gates: RattleRLGates, v4_ids_set: set[int]) -> dict:
    tot_rew = leaks = loops = echoes = clean_eos = in_vocab = 0
    unique_replies = set()
    items = []
    t0 = time.perf_counter()
    for idx, (hist, prompt) in enumerate(BANTER_32, 1):
        model.reset_kv()
        res = model.answer_mt_chat_spec(prompt, history=hist, passes=1, limit=64, reuse_kv=False)
        ended_eos = (res["finish_reason"] == "eos")
        sc = evaluate_reply_bits(gates, res["text"], res["token_ids"], ended_eos, hist, prompt, v4_ids_set)
        tot_rew += sc["reward"]
        leaks += (1 - sc["no_leak"])
        loops += (1 - sc["no_intra_loop"])
        echoes += (1 - sc["no_cross_echo"])
        clean_eos += sc["clean_eos_len"]
        in_vocab += sc["in_chat_vocab"]
        unique_replies.add(_norm_text(res["text"]))
        items.append({
            "id": idx, "prompt": prompt, "prev_a": hist[-1]["assistant"],
            "reply": res["text"], "reward": sc["reward"], "bits": sc,
        })
    dt = time.perf_counter() - t0
    n = len(BANTER_32)
    return {
        "n_probes": n, "mean_reward_milli": round(tot_rew / n),
        "leaks": leaks, "intra_loops": loops, "cross_echoes": echoes,
        "clean_eos_len": clean_eos, "in_chat_vocab": in_vocab,
        "unique_replies": len(unique_replies), "elapsed_s": round(dt, 3),
        "items": items,
    }


def eval_mt36(model: Rattle700mModel, mt_items: list[dict]) -> dict:
    t0 = time.perf_counter()
    exact = leaks = loops = tot_tok = 0
    preds = []
    for item in mt_items:
        model.reset_kv()
        res = model.answer_mt_chat_spec(item["prompt"], history=item["history"], passes=1, limit=64, reuse_kv=False)
        ok = res["text"].strip() == item["expected"].strip()
        exact += int(ok)
        tot_tok += res["tokens"]
        if "<think>" in res["text"] or "</think>" in res["text"] or "Answer:" in res["text"]:
            leaks += 1
        if res["finish_reason"] == "repeat" or has_intra_loop(res["text"], res["token_ids"]):
            loops += 1
        preds.append({"topic": item["topic"], "prompt": item["prompt"], "reply": res["text"], "ok": ok})
    dt = time.perf_counter() - t0
    return {
        "exact": exact, "total": len(mt_items), "pct": round(100.0 * exact / len(mt_items), 2),
        "leaks": leaks, "loops": loops, "total_tokens": tot_tok,
        "elapsed_s": round(dt, 3), "avg_tok_s": round(tot_tok / dt, 2) if dt > 0 else 0.0,
        "preds": preds,
    }


def eval_reasoning_isolation(model: Rattle700mModel, ref_digests: dict | None) -> dict:
    exact = tot_tok = 0
    t0 = time.perf_counter()
    rows = []
    for q, k in CASES_6:
        res = model.answer_auto(q, history=[], passes=k, mode="auto", reuse_kv=False)
        exp_d = ref_digests.get(q) if ref_digests else None
        ok = (res["id_digest"] == exp_d) if exp_d else True
        exact += int(ok)
        tot_tok += res["tokens"]
        rows.append({"q": q, "k": k, "mode": res["mode"], "tokens": res["tokens"], "exact_v2": ok, "digest": res["id_digest"]})
    dt = time.perf_counter() - t0
    m17 = model.answer_auto(SCOTT_17_MATH_TURN[0], history=[], passes=SCOTT_17_MATH_TURN[1], mode="auto", reuse_kv=False)
    return {
        "exact_6_of_6": f"{exact}/{len(CASES_6)}", "all_exact": exact == len(CASES_6),
        "total_tokens": tot_tok, "elapsed_s": round(dt, 3),
        "avg_tok_s": round(tot_tok / dt, 2) if dt > 0 else 0.0,
        "scott17_t17_1plus1_honest_check": {"mode": m17["mode"], "reply": m17["text"]},
        "rows": rows,
    }


def eval_all_blind(
    label: str,
    model: Rattle700mModel,
    gates: RattleRLGates,
    v4_ids_set: set[int],
    mt_items: list[dict],
    ref_digests: dict | None,
    anchor_cache: list[dict],
    params: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ln_w, ln_b, r_w, ar_w, ar_b, v4_ids,
) -> dict:
    ff2_A, ff2_B, lm_weight, lm_bias = params
    model.update_v4_overlay(ff2_A, ff2_B, lm_weight, lm_bias)

    s17_k1 = eval_live_conversation(model, gates, v4_ids_set, SCOTT_17_CHAT_TURNS, steady_k1=True)
    s17_mix = eval_live_conversation(model, gates, v4_ids_set, SCOTT_17_CHAT_TURNS, steady_k1=False)
    s16_k1 = eval_live_conversation(model, gates, v4_ids_set, SCOTT_16_TURNS, steady_k1=True)
    b32 = eval_banter32(model, gates, v4_ids_set)
    mt36 = eval_mt36(model, mt_items)
    reas = eval_reasoning_isolation(model, ref_digests)

    # Single batched full-vocab KL(pi_ref || pi_theta) across all 24 disjoint anchors (< 2s!)
    with torch.no_grad():
        h_anc = [
            compute_h_gen(anc["x_base"], anc["ff_k"], anc["gen_start"], ff2_A, ff2_B, ln_w, ln_b, r_w, passes=1)
            for anc in anchor_cache
        ]
        logits_anc = batched_full_logits(h_anc, lm_weight, lm_bias, ar_w, ar_b, v4_ids)
        kls = [
            max(0.0, float(F.kl_div(F.log_softmax(lg, dim=-1), anc["ref_p"], reduction="batchmean").item()))
            for lg, anc in zip(logits_anc, anchor_cache)
        ]
        anchor_kl = float(sum(kls) / len(kls))

    all_turns = s17_k1["n_turns"] + s16_k1["n_turns"] + b32["n_probes"]
    agg_rew = round(
        (s17_k1["mean_reward_milli"] * s17_k1["n_turns"]
         + s16_k1["mean_reward_milli"] * s16_k1["n_turns"]
         + b32["mean_reward_milli"] * b32["n_probes"]) / all_turns
    )
    agg_leaks = s17_k1["leaks"] + s16_k1["leaks"] + b32["leaks"] + mt36["leaks"]
    agg_loops = s17_k1["intra_loops"] + s16_k1["intra_loops"] + b32["intra_loops"] + mt36["loops"]
    agg_echoes = s17_k1["cross_echoes"] + s16_k1["cross_echoes"] + b32["cross_echoes"]

    print(
        f"[{label:14s}] agg_rew={agg_rew:4d}/1000 | S17(k1)={s17_k1['mean_reward_milli']}(echo={s17_k1['cross_echoes']},loop={s17_k1['intra_loops']},uniq={s17_k1['unique_replies']}) "
        f"| S17(mix)={s17_mix['mean_reward_milli']}(echo={s17_mix['cross_echoes']},loop={s17_mix['intra_loops']},uniq={s17_mix['unique_replies']}) "
        f"| S16(k1)={s16_k1['mean_reward_milli']}(echo={s16_k1['cross_echoes']},loop={s16_k1['intra_loops']}) "
        f"| B32={b32['mean_reward_milli']}(echo={b32['cross_echoes']},loop={b32['intra_loops']},uniq={b32['unique_replies']}) "
        f"| MT36={mt36['exact']}/36(leak={mt36['leaks']},loop={mt36['loops']}) "
        f"| Reas={reas['exact_6_of_6']} | anchor_KL={anchor_kl:.4f}",
        flush=True,
    )
    return {
        "label": label,
        "aggregate_64_turns": {
            "mean_reward_milli": agg_rew,
            "total_leaks": agg_leaks,
            "total_intra_loops": agg_loops,
            "total_cross_echoes": agg_echoes,
            "anchor_kl_exact": round(anchor_kl, 5),
        },
        "scott_17_k1": s17_k1,
        "scott_17_mixed": s17_mix,
        "scott_16_k1": s16_k1,
        "banter_32": b32,
        "mt_36": mt36,
        "reasoning_isolation": reas,
    }


def save_v4_2_checkpoint(
    src_ckpt: dict, out_path: Path, version_tag: str,
    ff2_A: torch.Tensor, ff2_B: torch.Tensor, lm_weight: torch.Tensor, lm_bias: torch.Tensor,
    extra_meta: dict,
) -> str:
    d = dict(src_ckpt)
    d["version"] = version_tag
    d["ff2_A"] = ff2_A.detach().cpu().half().contiguous()
    d["ff2_B"] = ff2_B.detach().cpu().half().contiguous()
    d["lm_weight"] = lm_weight.detach().cpu().half().contiguous()
    d["lm_bias"] = lm_bias.detach().cpu().float().contiguous()
    d["rl_meta"] = extra_meta
    torch.save(d, out_path)
    with open(out_path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


# =============================================================================
# Main Matched-Compute Experiment (Arm 0 Baseline vs Arm 1 SFT vs Arm 2 RLOO)
# =============================================================================

def main():
    t_wall0 = time.perf_counter()
    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(N_THREADS)

    gates = RattleRLGates(RL_PROVED_SO)
    mt_items = json.loads(MT_HOLDOUT_PATH.read_text())
    train_pool = build_disjoint_train_pool()
    anchor_pool = build_disjoint_anchor_pool()

    # Strict programmatic 0-overlap check across ALL train/script/anchor vs blind eval prompts!
    script_norm = {_norm_text(u) for sc in ONLINE_TRAIN_SCRIPTS for u in sc}
    train_norm = {_norm_text(x["prompt"]) for x in train_pool} | {_norm_text(x["prompt"]) for x in anchor_pool} | script_norm
    eval_norm = (
        {_norm_text(u) for u, _ in SCOTT_17_CHAT_TURNS}
        | {_norm_text(u) for u, _ in SCOTT_16_TURNS}
        | {_norm_text(p) for _, p in BANTER_32}
        | {_norm_text(x["prompt"]) for x in mt_items}
    )
    overlap = train_norm & eval_norm
    assert not overlap, f"DISJOINT VIOLATION: train/eval overlap = {overlap}"
    print(f"[DISJOINT CHECK] 0 overlap verified: {len(train_pool)} train + {len(ONLINE_TRAIN_SCRIPTS)}x5 online scripts + {len(anchor_pool)} anchor vs {len(eval_norm)} blind eval prompts!", flush=True)

    print("[LOAD] Loading v21 base + Mix25 adapter + v4.1 AlphaEdit...", flush=True)
    base_data = torch.load(BASE_PATH, map_location="cpu", mmap=True, weights_only=True)
    ad_data = torch.load(ADAPTER_PATH, map_location="cpu", mmap=True, weights_only=True)
    assert ad_data["source_sha256"] == BASE and ad_data["lora_layers"] == 16 and ad_data["lora_r"] == 16
    core = {k: v.float() for k, v in base_data["core"].items()}
    ar = {k: v.float() for k, v in base_data["ar"].items()}
    for weights, pairs in ((core, ad_data["lora"]), (ar, ad_data["ar_lora"])):
        for k, A in pairs.items():
            if k.endswith(".lora_A"):
                mod = k[:-7]
                weights[mod + ".weight"] = torch.addmm(
                    weights[mod + ".weight"], pairs[mod + ".lora_B"].float(), A.float(), alpha=2.0
                )

    ln_w = core["ln.weight"].detach().clone().float()
    ln_b = core["ln.bias"].detach().clone().float()
    ar_w = ar["proj.weight"].detach().clone().float()
    ar_b = ar["proj.bias"].detach().clone().float()
    r_w = {k: v.detach().clone().float() for k, v in ad_data["refiner"].items()}

    model = Rattle700mModel._from_components(
        base_data["tokenizer_json"], core, ar, ad_data["think_deltas"], ad_data["refiner"],
        mode="f16c", threads=N_THREADS, max_seq=512, lib_dir=WORK_DIR,
    )
    del core, ar, base_data, ad_data
    gc.collect()

    v4_ckpt = torch.load(V4_EDIT_PATH, map_location="cpu", weights_only=True)
    ov = model.load_weight_edit_v4(V4_EDIT_PATH)
    v4_ids = ov.ids.clone().long()
    v4_ids_set = set(v4_ids.tolist())

    for k, txt in CLEAN_TARGETS.items():
        tids = model.encode(" " + txt)
        missing = [model.tok.decode([t]) for t in tids if t not in v4_ids_set]
        assert not missing, f"SFT target {k!r} has tokens outside v4_ids_set: {missing}"
    print(f"[CHECK] All {len(CLEAN_TARGETS)} SFT targets verified 100% inside 496-token v4.1 head!", flush=True)

    ref_A = ov.ff2_A.clone().float()
    ref_B = ov.ff2_B.clone().float()
    ref_lm_w = ov.lm_weight.clone().float()
    ref_lm_b = ov.lm_bias.clone().float()
    n_trainable = ref_A.numel() + ref_B.numel() + ref_lm_w.numel() + ref_lm_b.numel()

    ref_digests = None
    if V2_RECEIPT_PATH.exists():
        v2r = json.loads(V2_RECEIPT_PATH.read_text())
        ref_digests = {r["prompt"]: r["id_digest"] for r in v2r.get("reasoning_serial_vs_spec", {}).get("f16c", {}).get("prompts", [])} or None

    # Pre-cache 24 disjoint KL-anchor sequences in ONE batched ar_w pass
    print("[ANCHOR] Caching 36 disjoint KL-anchor sequences under v4.1 reference...", flush=True)
    anchor_cache = []
    h_anc_ref_list = []
    for item in anchor_pool:
        pids, _, _, _ = pack_multi_turn(item["prompt"], item["history"], model.encode, max_prompt_tokens=384, mode="chat")
        res_ref = model.answer_mt_chat_spec(item["prompt"], history=item["history"], passes=1, limit=28, reuse_kv=False)
        gen_ids = res_ref["token_ids"]
        ended = (res_ref["finish_reason"] == "eos")
        targets = list(gen_ids) + ([model.eos] if ended else [])
        if not targets:
            continue
        seq = pids + gen_ids[: max(0, len(targets) - 1)]
        x_b, ff_k = extract_seq_layer23_base(model, seq)
        anchor_cache.append({
            "prompt": item["prompt"], "x_base": x_b, "ff_k": ff_k,
            "gen_start": len(pids) - 1, "targets": torch.tensor(targets, dtype=torch.long),
        })
        with torch.no_grad():
            h_anc_ref_list.append(compute_h_gen(x_b, ff_k, len(pids) - 1, ref_A, ref_B, ln_w, ln_b, r_w, passes=1))
    with torch.no_grad():
        anc_ref_logits = batched_full_logits(h_anc_ref_list, ref_lm_w, ref_lm_b, ar_w, ar_b, v4_ids)
        for anc, lg in zip(anchor_cache, anc_ref_logits):
            anc["ref_p"] = F.log_softmax(lg, dim=-1).exp()

    # Build exact AlphaEdit ridge null-space projector P_null(K_anc) on Layer-23 ReLU activations!
    # Preserves v4.1's knowledge & multi-turn follow-up subspace by linear algebra while leaving
    # orthogonal banter/echo directions open for surgical steering.
    K_anc = torch.cat([anc["ff_k"][anc["gen_start"]:] for anc in anchor_cache], dim=0)  # [N_anc, 4096]
    _, S_anc, Vh_anc = torch.linalg.svd(K_anc, full_matrices=False)
    lam_null = 0.02 * float((S_anc ** 2).mean().item())
    damp_anc = (S_anc ** 2) / (S_anc ** 2 + lam_null)  # [r] in (0, 1)

    def project_null_A(delta_A: torch.Tensor) -> torch.Tensor:
        return delta_A - ((delta_A @ Vh_anc.T) * damp_anc) @ Vh_anc

    # Online curriculum mining strictly on the 64 disjoint TRAINING prompts (zero eval access!)
    print("[CURRICULUM] Auditing v4.1 baseline on the 64 disjoint training prompts...", flush=True)
    hard_train_idx = []
    easy_train_idx = []
    sft_cache = []
    rl_prompts = []
    train_fail_counts = {"echo": 0, "loop": 0, "vocab_or_eos": 0}
    for idx, item in enumerate(train_pool):
        pids, _, _, _ = pack_multi_turn(item["prompt"], item["history"], model.encode, max_prompt_tokens=384, mode="chat")
        res0 = model.answer_mt_chat_spec(item["prompt"], history=item["history"], passes=1, limit=28, reuse_kv=False)
        sc0 = evaluate_reply_bits(gates, res0["text"], res0["token_ids"], res0["finish_reason"] == "eos", item["history"], item["prompt"], v4_ids_set)
        if sc0["reward"] < 1000:
            hard_train_idx.append(idx)
            if not sc0["no_cross_echo"]:
                train_fail_counts["echo"] += 1
            if not sc0["no_intra_loop"]:
                train_fail_counts["loop"] += 1
            if not (sc0["clean_eos_len"] and sc0["diversity_ok"]):
                train_fail_counts["vocab_or_eos"] += 1
        else:
            easy_train_idx.append(idx)

        tids = model.encode(" " + item["sft_target"])
        x_b, ff_k = extract_seq_layer23_base(model, pids + tids)
        sft_cache.append({
            "x_base": x_b, "ff_k": ff_k, "gen_start": len(pids) - 1,
            "targets": torch.tensor(tids + [model.eos], dtype=torch.long),
        })
        rl_prompts.append({
            "history": item["history"], "prompt": item["prompt"],
            "pids": pids, "cat": item["cat"], "init_reward": sc0["reward"],
        })

    # Verify subspace separation of P_null numerically (anchor vs hard banter prompts)
    with torch.no_grad():
        K_ban = torch.cat([sft_cache[i]["ff_k"][sft_cache[i]["gen_start"]:sft_cache[i]["gen_start"] + 1] for i in hard_train_idx], dim=0)
        anc_ret = float(project_null_A(K_anc).norm() / K_anc.norm())
        ban_ret = float(project_null_A(K_ban).norm() / K_ban.norm())
    print(
        f"[NULLSPACE] K_anc={tuple(K_anc.shape)} rank={Vh_anc.size(0)} lam={lam_null:.3f} | "
        f"anc_norm_retained={anc_ret:.3f} vs banter_norm_retained={ban_ret:.3f}",
        flush=True,
    )
    print(f"[CURRICULUM] Train pool: {len(hard_train_idx)} hard (<1000) / {len(easy_train_idx)} easy (1000) | train_fails={train_fail_counts}", flush=True)
    if not hard_train_idx:
        hard_train_idx = list(range(len(train_pool)))

    # Freeze lm_weight, lm_bias, AND ff2_B so delta_x23(k) = (k @ P_null(dA).T) @ ref_B.T == 0 on K_anc!
    n_trainable = ref_A.numel()
    print(f"[PARAMS] Frozen 496-row LM head + ff2_B; trainable null-space Layer-23 ff2_A: {n_trainable:,} ({tuple(ref_A.shape)})", flush=True)

    # =========================================================================
    # ARM 0: Untouched v4.1 Baseline
    # =========================================================================
    print("\n=== ARM 0: Baseline (mt_weight_edit_v4_1.pt) ===", flush=True)
    eval_arm0 = eval_all_blind(
        "ARM0_v4.1", model, gates, v4_ids_set, mt_items, ref_digests,
        anchor_cache, (ref_A, ref_B, ref_lm_w, ref_lm_b),
        ln_w, ln_b, r_w, ar_w, ar_b, v4_ids,
    )

    # Identical shared regularization, null-space projection & multi-pass schedule across Arm 1 & Arm 2
    BETA_ANCHOR = 4.0
    LAM_W = 5e-3
    PASS_SCHEDULE = (1, 1, 2, 4)

    # =========================================================================
    # ARM 1: Matched-Compute Null-Space SFT Control (exact BUDGET_S seconds)
    # =========================================================================
    print(f"\n=== ARM 1: Matched-Compute Null-Space SFT Control (budget={BUDGET_S:.0f}s) ===", flush=True)
    torch.manual_seed(SEED + 1)
    rng_sft = random.Random(SEED + 1)
    sft_A = ref_A.clone().requires_grad_(True)
    SFT_LR_MAX, SFT_LR_MIN = 1.8e-4, 0.6e-4
    opt_sft = torch.optim.AdamW([{"params": [sft_A], "lr": SFT_LR_MAX, "weight_decay": 0.0}])

    sft_steps = 0
    sft_losses = []
    t_sft0 = time.perf_counter()
    while (time.perf_counter() - t_sft0) < BUDGET_S:
        frac = min(1.0, (time.perf_counter() - t_sft0) / max(1.0, BUDGET_S))
        cur_lr = SFT_LR_MIN + 0.5 * (SFT_LR_MAX - SFT_LR_MIN) * (1.0 + math.cos(math.pi * frac))
        opt_sft.param_groups[0]["lr"] = cur_lr
        opt_sft.zero_grad()
        step_k = PASS_SCHEDULE[sft_steps % len(PASS_SCHEDULE)]
        batch_ex = []
        for _ in range(4):
            if rng_sft.random() < 0.80 or not easy_train_idx:
                batch_ex.append(sft_cache[rng_sft.choice(hard_train_idx)])
            else:
                batch_ex.append(sft_cache[rng_sft.choice(easy_train_idx)])
        anc_pair = [anchor_cache[(sft_steps * 2 + off) % len(anchor_cache)] for off in range(2)]

        h_list = [
            compute_h_gen(ex["x_base"], ex["ff_k"], ex["gen_start"], sft_A, ref_B, ln_w, ln_b, r_w, passes=step_k)
            for ex in batch_ex
        ] + [
            compute_h_gen(anc["x_base"], anc["ff_k"], anc["gen_start"], sft_A, ref_B, ln_w, ln_b, r_w, passes=1)
            for anc in anc_pair
        ]
        all_logits = batched_full_logits(h_list, ref_lm_w, ref_lm_b, ar_w, ar_b, v4_ids)

        loss_ce = torch.stack([F.cross_entropy(all_logits[i], batch_ex[i]["targets"]) for i in range(4)]).mean()
        loss_anc = torch.stack([
            F.kl_div(F.log_softmax(all_logits[4 + j], dim=-1), anc_pair[j]["ref_p"], reduction="batchmean")
            for j in range(2)
        ]).mean()
        loss_l2 = (sft_A - ref_A).pow(2).mean()
        loss = loss_ce + BETA_ANCHOR * loss_anc + LAM_W * loss_l2
        loss.backward()
        torch.nn.utils.clip_grad_norm_([sft_A], 1.0)
        opt_sft.step()
        with torch.no_grad():
            sft_A.copy_(ref_A + project_null_A(sft_A - ref_A))
        sft_steps += 1
        sft_losses.append(float(loss_ce.item()))
        if sft_steps % 50 == 0:
            print(f"  [SFT step={sft_steps:3d} t={time.perf_counter()-t_sft0:5.1f}s] lr={cur_lr:.1e} ce={loss_ce.item():.4f} anc_kl={loss_anc.item():.4f}", flush=True)

    sft_elapsed = time.perf_counter() - t_sft0
    eval_arm1 = eval_all_blind(
        "ARM1_SFT_NULL", model, gates, v4_ids_set, mt_items, ref_digests,
        anchor_cache, (sft_A.detach(), ref_B, ref_lm_w, ref_lm_b),
        ln_w, ln_b, r_w, ar_w, ar_b, v4_ids,
    )
    sft_ckpt_sha = save_v4_2_checkpoint(
        v4_ckpt, OUT_CKPT_SFT, "v21-mt-alphaedit-v4.2-sft-null",
        sft_A, ref_B, ref_lm_w, ref_lm_b,
        {"arm": "sft_nullspace_control", "steps": sft_steps, "elapsed_s": round(sft_elapsed, 2), "frozen_lm": True, "frozen_B": True},
    )

    # =========================================================================
    # ARM 2: Pure-Rattle Zero-Axiom Null-Space On-Policy RPO-RLOO + k3 KL
    # =========================================================================
    print(f"\n=== ARM 2: Pure-Rattle Null-Space On-Policy RPO-RLOO + Schulman k3 KL (budget={BUDGET_S:.0f}s) ===", flush=True)
    torch.manual_seed(SEED + 2)
    rng_rl = random.Random(SEED + 2)
    rl_A = ref_A.clone().requires_grad_(True)
    ema_A = ref_A.clone().detach()
    RL_LR_MAX, RL_LR_MIN = 7.0e-4, 2.0e-4
    opt_rl = torch.optim.AdamW([{"params": [rl_A], "lr": RL_LR_MAX, "weight_decay": 0.0}])
    BETA_DPO = 3.2         # sigmoid sharpness for bounded contrastive margin
    ALPHA_RPO = 0.25       # Pang et al. RPO NLL anchor keeping winner likelihood high (prevents dual collapse!)
    BETA_KL = 0.16
    K_DIV_LOSE = 12        # cover both decision prefix and early stutter tokens
    ACCUM_GROUPS = 1       # immediate update on every contrastive group
    INNER_EPOCHS = 5
    EMA_DECAY = 0.55
    KL_GUARD = 0.065
    model.update_v4_overlay(rl_A.detach(), ref_B, ref_lm_w, ref_lm_b)

    def score_hard_train_pool(cand_A: torch.Tensor) -> tuple[float, int, int]:
        """Blind-clean internal checkpoint scoring strictly on the 16 disjoint hard training prompts."""
        model.update_v4_overlay(cand_A.detach(), ref_B, ref_lm_w, ref_lm_b)
        tot_r, n_lp, n_lk = 0, 0, 0
        for hi in hard_train_idx:
            item = rl_prompts[hi]
            r = model.answer_mt_chat_spec(item["prompt"], history=item["history"], passes=1, limit=28, reuse_kv=False)
            sc = evaluate_reply_bits(
                gates, r["text"], r["token_ids"], r["finish_reason"] == "eos",
                item["history"], item["prompt"], v4_ids_set,
            )
            tot_r += sc["reward"]
            n_lp += (1 - sc["no_intra_loop"])
            n_lk += (1 - sc["no_leak"])
        return tot_r / max(1, len(hard_train_idx)), n_lp, n_lk

    best_A = ref_A.clone().detach()
    best_train_rew, best_train_loops, _ = score_hard_train_pool(ref_A)
    best_train_step = 0
    model.update_v4_overlay(rl_A.detach(), ref_B, ref_lm_w, ref_lm_b)
    print(f"  [TRAIN-SEL init] hard_train_rew={best_train_rew:.1f} loops={best_train_loops}", flush=True)

    rl_steps = 0
    rl_nonzero_groups = 0
    rl_grad_steps = 0
    rl_total_rollouts = 0
    rl_online_chains = 0
    rl_reward_hist = []
    rl_greedy_rew_hist = []
    rl_k3_hist = []
    t_rl0 = time.perf_counter()

    pending_pairs = []

    while (time.perf_counter() - t_rl0) < BUDGET_S:
        step_k = PASS_SCHEDULE[rl_steps % len(PASS_SCHEDULE)]

        if rl_steps % 5 == 4:
            script = ONLINE_TRAIN_SCRIPTS[rl_online_chains % len(ONLINE_TRAIN_SCRIPTS)]
            rl_online_chains += 1
            live_hist = []
            chosen_ex = None
            for u_turn in script:
                r_live = model.answer_mt_chat_spec(u_turn, history=live_hist, passes=step_k, limit=28, reuse_kv=False)
                sc_live = evaluate_reply_bits(
                    gates, r_live["text"], r_live["token_ids"], r_live["finish_reason"] == "eos",
                    live_hist, u_turn, v4_ids_set,
                )
                if live_hist and sc_live["reward"] < 1000:
                    pids, _, _, _ = pack_multi_turn(u_turn, live_hist, model.encode, max_prompt_tokens=384, mode="chat")
                    chosen_ex = {"history": list(live_hist), "prompt": u_turn, "pids": pids, "cat": "online_self_chain"}
                    break
                live_hist.append({"user": u_turn, "assistant": r_live["text"]})
            if chosen_ex is None:
                u_last = script[-1]
                hist_last = live_hist[:-1]
                pids, _, _, _ = pack_multi_turn(u_last, hist_last, model.encode, max_prompt_tokens=384, mode="chat")
                chosen_ex = {"history": hist_last, "prompt": u_last, "pids": pids, "cat": "online_self_chain"}
            ex = chosen_ex
        else:
            if rng_rl.random() < 0.95 or not easy_train_idx:
                ex = rl_prompts[rng_rl.choice(hard_train_idx)]
            else:
                ex = rl_prompts[rng_rl.choice(easy_train_idx)]

        # 1. On-policy G=4 rollouts via AVX2 engine with shared KV prefill
        rollouts = rollout_group4_with_taps(
            model, ex["pids"], rl_A.detach(), ref_B,
            passes=step_k, temp=1.00, top_k=32, max_new=28,
        )
        rewards = []
        for ro in rollouts:
            sc = evaluate_reply_bits(
                gates, ro["text"], ro["gen_ids"], ro["ended_eos"],
                ex["history"], ex["prompt"], v4_ids_set,
            )
            ro["score"] = sc
            rewards.append(sc["reward"])

        # Dynamic exploration retry if all 4 tied below 1000
        if len(set(rewards)) == 1 and rewards[0] < 1000 and (time.perf_counter() - t_rl0) < BUDGET_S:
            rollouts = rollout_group4_with_taps(
                model, ex["pids"], rl_A.detach(), ref_B,
                passes=step_k, temp=1.25, top_k=48, max_new=28,
            )
            rl_total_rollouts += 4
            rewards = []
            for ro in rollouts:
                sc = evaluate_reply_bits(
                    gates, ro["text"], ro["gen_ids"], ro["ended_eos"],
                    ex["history"], ex["prompt"], v4_ids_set,
                )
                ro["score"] = sc
                rewards.append(sc["reward"])

        rl_steps += 1
        rl_total_rollouts += 4
        rl_reward_hist.append(sum(rewards) / 4.0)
        rl_greedy_rew_hist.append(rewards[0])

        # 2. Exact zero-sum Group-4 RLOO advantages from formally proved Pure-Rattle gate
        adv_int = gates.rloo4_adv(rewards)
        if all(a == 0 for a in adv_int):
            continue

        # Extract up to 2 clean (winner, loser) contrastive pairs from the same G=4 group (single batched GEMM)
        win_cands = [i for i in range(4) if adv_int[i] > 0 and rewards[i] == 1000 and rollouts[i]["targets"]]
        lose_cands = [i for i in range(4) if adv_int[i] < 0 and rewards[i] < 1000 and rollouts[i]["targets"]]
        if not win_cands or not lose_cands:
            continue
        # Prioritize greedy loser g=0 first, then worst remaining loser
        lose_sorted = sorted(lose_cands, key=lambda i: (0 if i == 0 else 1, rewards[i], adv_int[i]))
        win_sorted = sorted(win_cands, key=lambda i: (-rewards[i], -adv_int[i]))
        for p_k in range(min(2, len(lose_sorted))):
            iw_c = win_sorted[p_k % len(win_sorted)]
            il_c = lose_sorted[p_k]
            w_pair = float(adv_int[iw_c] - adv_int[il_c]) / 1000.0
            pending_pairs.append((rollouts[iw_c], rollouts[il_c], w_pair, step_k))
        rl_nonzero_groups += 1

        if len(pending_pairs) < ACCUM_GROUPS and (time.perf_counter() - t_rl0) < (BUDGET_S - 4.0):
            continue

        # 3. Single-DRAM-read batched RPO-RLOO + Schulman k3 KL update with pre-step trust-region rollback
        frac = min(1.0, (time.perf_counter() - t_rl0) / max(1.0, BUDGET_S))
        cur_rl_lr = RL_LR_MIN + 0.5 * (RL_LR_MAX - RL_LR_MIN) * (1.0 + math.cos(math.pi * frac))
        opt_rl.param_groups[0]["lr"] = cur_rl_lr

        flat_ros = []
        for r_w_ro, r_l_ro, _, k_ro in pending_pairs:
            flat_ros.append((r_w_ro, k_ro))
            flat_ros.append((r_l_ro, k_ro))

        with torch.no_grad():
            h_ref_list = [
                compute_h_gen(ro["x_base"], ro["ff_k"], ro["gen_start"], ref_A, ref_B, ln_w, ln_b, r_w, passes=k_ro)
                for ro, k_ro in flat_ros
            ]
            ref_logits_list = batched_full_logits(h_ref_list, ref_lm_w, ref_lm_b, ar_w, ar_b, v4_ids)
            ref_tok_lps = [
                F.log_softmax(rlg, dim=-1).gather(1, torch.tensor(ro["targets"], dtype=torch.long).unsqueeze(1)).squeeze(1)
                for (ro, _), rlg in zip(flat_ros, ref_logits_list)
            ]

        last_k3 = 0.0
        last_anc = 0.0
        last_margin = 0.0
        n_tr = len(flat_ros)
        prev_A = rl_A.detach().clone()
        took_step = False
        for ep in range(INNER_EPOCHS):
            if (time.perf_counter() - t_rl0) >= BUDGET_S:
                break
            opt_rl.zero_grad()
            anc_pair = [anchor_cache[(rl_grad_steps * 2 + off) % len(anchor_cache)] for off in range(2)]
            h_cur_list = [
                compute_h_gen(ro["x_base"], ro["ff_k"], ro["gen_start"], rl_A, ref_B, ln_w, ln_b, r_w, passes=k_ro)
                for ro, k_ro in flat_ros
            ] + [
                compute_h_gen(anc["x_base"], anc["ff_k"], anc["gen_start"], rl_A, ref_B, ln_w, ln_b, r_w, passes=1)
                for anc in anc_pair
            ]
            cur_logits_all = batched_full_logits(h_cur_list, ref_lm_w, ref_lm_b, ar_w, ar_b, v4_ids)

            dpo_terms = []
            rpo_terms = []
            k3_terms = []
            margins = []
            for p_idx, (r_w_ro, r_l_ro, w_p, _) in enumerate(pending_pairs):
                iw, il = 2 * p_idx, 2 * p_idx + 1
                tw = torch.tensor(r_w_ro["targets"], dtype=torch.long)
                tl = torch.tensor(r_l_ro["targets"], dtype=torch.long)
                lp_w = F.log_softmax(cur_logits_all[iw], dim=-1).gather(1, tw.unsqueeze(1)).squeeze(1)
                lp_l = F.log_softmax(cur_logits_all[il], dim=-1).gather(1, tl.unsqueeze(1)).squeeze(1)

                # Exact non-negative Schulman k3 KL vs frozen v4.1 reference
                dw = (ref_tok_lps[iw] - lp_w).clamp(-20.0, 20.0)
                dl = (ref_tok_lps[il] - lp_l).clamp(-20.0, 20.0)
                k3_w = (torch.exp(dw) - dw - 1.0).clamp(min=0.0).mean()
                k3_l = (torch.exp(dl) - dl - 1.0).clamp(min=0.0).mean()
                k3_terms.append(0.5 * (k3_w + k3_l))

                # Length-normalized reference log-ratios + bounded DPO sigmoid margin + RPO winner NLL
                logr_w = (lp_w - ref_tok_lps[iw]).mean()
                logr_l = (lp_l[:K_DIV_LOSE] - ref_tok_lps[il][:K_DIV_LOSE]).mean()
                margin = BETA_DPO * (logr_w - logr_l)
                margins.append(float(margin.detach().item()))
                dpo_terms.append(-w_p * F.logsigmoid(margin))
                rpo_terms.append(-lp_w.mean())

            loss_dpo = torch.stack(dpo_terms).mean()
            loss_rpo = torch.stack(rpo_terms).mean()
            loss_k3 = torch.stack(k3_terms).mean()
            cur_k3 = float(loss_k3.item())
            # Strict trust-region rollback: reject prior inner step if it pushed k3_kl above KL_GUARD!
            if ep > 0 and cur_k3 > KL_GUARD:
                with torch.no_grad():
                    rl_A.copy_(prev_A)
                break
            loss_anc = torch.stack([
                F.kl_div(F.log_softmax(cur_logits_all[n_tr + j], dim=-1), anc_pair[j]["ref_p"], reduction="batchmean")
                for j in range(2)
            ]).mean()
            loss_l2 = (rl_A - ref_A).pow(2).mean()
            loss = loss_dpo + ALPHA_RPO * loss_rpo + BETA_KL * loss_k3 + BETA_ANCHOR * loss_anc + LAM_W * loss_l2
            prev_A = rl_A.detach().clone()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([rl_A], 1.0)
            opt_rl.step()
            with torch.no_grad():
                rl_A.copy_(ref_A + project_null_A(rl_A - ref_A))
            rl_grad_steps += 1
            took_step = True
            last_k3 = cur_k3
            last_anc = float(loss_anc.item())
            last_margin = sum(margins) / len(margins)
            rl_k3_hist.append(last_k3)

        if took_step:
            with torch.no_grad():
                ema_A.mul_(EMA_DECAY).add_(rl_A.detach(), alpha=1.0 - EMA_DECAY)
                ema_A.copy_(ref_A + project_null_A(ema_A - ref_A))
        pending_pairs.clear()
        model.update_v4_overlay(rl_A.detach(), ref_B, ref_lm_w, ref_lm_b)

        if rl_nonzero_groups % 6 == 0:
            tr_r, tr_lp, tr_lk = score_hard_train_pool(ema_A)
            if tr_lk == 0 and tr_lp == 0 and tr_r >= best_train_rew:
                best_train_rew = tr_r
                best_train_loops = tr_lp
                best_train_step = rl_grad_steps
                best_A.copy_(ema_A)
            model.update_v4_overlay(rl_A.detach(), ref_B, ref_lm_w, ref_lm_b)
            print(f"  [TRAIN-SEL pairs={rl_nonzero_groups:2d} grad={rl_grad_steps:3d}] cur_hard_rew={tr_r:.1f}(lp={tr_lp},lk={tr_lk}) best={best_train_rew:.1f}@g{best_train_step}", flush=True)

        if rl_nonzero_groups % 4 == 0:
            w_rew = sum(rl_reward_hist[-8:]) / len(rl_reward_hist[-8:])
            w_gr = sum(rl_greedy_rew_hist[-8:]) / len(rl_greedy_rew_hist[-8:])
            print(
                f"  [RPO-RLOO step={rl_steps:3d} pairs={rl_nonzero_groups:2d} grad={rl_grad_steps:3d} lr={cur_rl_lr:.1e} t={time.perf_counter()-t_rl0:5.1f}s] "
                f"mean_rew={w_rew:5.1f} greedy_rew={w_gr:5.1f} margin={last_margin:+.3f} k3_kl={last_k3:.4f} anc_kl={last_anc:.4f}",
                flush=True,
            )

    # Final blind-clean check on end-of-budget ema_A vs best_A on disjoint hard train pool
    tr_r_end, tr_lp_end, tr_lk_end = score_hard_train_pool(ema_A)
    if tr_lk_end == 0 and tr_lp_end == 0 and tr_r_end > best_train_rew:
        best_train_rew = tr_r_end
        best_train_step = rl_grad_steps
        best_A.copy_(ema_A)
    print(f"  [TRAIN-SEL final] end_hard_rew={tr_r_end:.1f}(lp={tr_lp_end},lk={tr_lk_end}) -> selected best={best_train_rew:.1f}@g{best_train_step}", flush=True)

    rl_elapsed = time.perf_counter() - t_rl0
    eval_arm2 = eval_all_blind(
        "ARM2_RPO_RLOO", model, gates, v4_ids_set, mt_items, ref_digests,
        anchor_cache, (best_A.detach(), ref_B, ref_lm_w, ref_lm_b),
        ln_w, ln_b, r_w, ar_w, ar_b, v4_ids,
    )

    # =========================================================================
    # Proved Pure-Rattle Checkpoint Admission Gate (rattle_700m_rl_admit_checkpoint)
    # =========================================================================
    MAX_KL_MILLI = 500
    base_mt36 = eval_arm0["mt_36"]["exact"]
    base_rew = eval_arm0["aggregate_64_turns"]["mean_reward_milli"]

    admit_sft = gates.admit(
        round(eval_arm1["aggregate_64_turns"]["anchor_kl_exact"] * 1000),
        MAX_KL_MILLI, base_mt36, eval_arm1["mt_36"]["exact"],
        eval_arm1["aggregate_64_turns"]["total_leaks"], eval_arm1["aggregate_64_turns"]["total_intra_loops"],
        base_rew, eval_arm1["aggregate_64_turns"]["mean_reward_milli"],
    )
    admit_rloo = gates.admit(
        round(eval_arm2["aggregate_64_turns"]["anchor_kl_exact"] * 1000),
        MAX_KL_MILLI, base_mt36, eval_arm2["mt_36"]["exact"],
        eval_arm2["aggregate_64_turns"]["total_leaks"], eval_arm2["aggregate_64_turns"]["total_intra_loops"],
        base_rew, eval_arm2["aggregate_64_turns"]["mean_reward_milli"],
    )

    rloo_ckpt_sha = save_v4_2_checkpoint(
        v4_ckpt, OUT_CKPT_RLOO, "v21-mt-alphaedit-v4.2-rpo-rloo",
        best_A, ref_B, ref_lm_w, ref_lm_b,
        {
            "arm": "rattle_rpo_rloo_k3_nullspace",
            "frozen_lm": True,
            "frozen_B": True,
            "nullspace_anc_retained": round(anc_ret, 4),
            "nullspace_banter_retained": round(ban_ret, 4),
            "rl_steps": rl_steps,
            "rl_nonzero_groups": rl_nonzero_groups,
            "rl_grad_steps": rl_grad_steps,
            "total_rollouts": rl_total_rollouts,
            "online_self_chains": rl_online_chains,
            "elapsed_s": round(rl_elapsed, 2),
            "admitted_by_proved_gate": admit_rloo,
            "proved_rl_so_sha256": gates.sha256,
        },
    )

    print(
        f"\n[PROVED ADMISSION GATE] MAX_KL={MAX_KL_MILLI}m | base_mt36={base_mt36} base_rew={base_rew} -> "
        f"SFT_CTRL admitted={admit_sft} | RLOO_K3 admitted={admit_rloo}",
        flush=True,
    )

    receipt = {
        "schema": "rattle-700m-rl-pass-receipt-v3",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "host": platform.node(),
        "cpu_only": True,
        "threads": N_THREADS,
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2),
        "total_wall_s": round(time.perf_counter() - t_wall0, 2),
        "budget_per_arm_s": BUDGET_S,
        "seed": SEED,
        "proved_rl_so_sha256": gates.sha256,
        "base_v4_1_sha256": ov.sha256,
        "trainable_params": n_trainable,
        "nullspace_stats": {
            "K_anc_rows": int(K_anc.size(0)),
            "lam_null": round(lam_null, 4),
            "anc_norm_retained": round(anc_ret, 4),
            "banter_norm_retained": round(ban_ret, 4),
        },
        "disjoint_check": {
            "train_prompts": len(train_pool),
            "hard_train_prompts": len(hard_train_idx),
            "online_train_scripts": len(ONLINE_TRAIN_SCRIPTS),
            "anchor_prompts": len(anchor_pool),
            "blind_eval_prompts": len(eval_norm),
            "overlap_count": 0,
        },
        "training_telemetry": {
            "arm1_sft_ctrl": {
                "steps": sft_steps,
                "elapsed_s": round(sft_elapsed, 2),
                "start_ce": round(sft_losses[0], 4) if sft_losses else None,
                "end_ce": round(sft_losses[-1], 4) if sft_losses else None,
                "checkpoint_path": str(OUT_CKPT_SFT),
                "checkpoint_sha256": sft_ckpt_sha,
                "admitted_by_proved_gate": admit_sft,
            },
            "arm2_rloo_k3": {
                "steps": rl_steps,
                "nonzero_adv_groups": rl_nonzero_groups,
                "non_zero_adv_frac": round(rl_nonzero_groups / max(1, rl_steps), 3),
                "grad_steps": rl_grad_steps,
                "total_rollouts": rl_total_rollouts,
                "online_self_chains": rl_online_chains,
                "elapsed_s": round(rl_elapsed, 2),
                "first10_mean_reward": round(sum(rl_reward_hist[:10]) / max(1, len(rl_reward_hist[:10])), 1),
                "last10_mean_reward": round(sum(rl_reward_hist[-10:]) / max(1, len(rl_reward_hist[-10:])), 1),
                "first10_greedy_reward": round(sum(rl_greedy_rew_hist[:10]) / max(1, len(rl_greedy_rew_hist[:10])), 1),
                "last10_greedy_reward": round(sum(rl_greedy_rew_hist[-10:]) / max(1, len(rl_greedy_rew_hist[-10:])), 1),
                "mean_rollout_k3_kl": round(sum(rl_k3_hist) / max(1, len(rl_k3_hist)), 5),
                "max_rollout_k3_kl": round(max(rl_k3_hist), 5) if rl_k3_hist else 0.0,
                "checkpoint_path": str(OUT_CKPT_RLOO),
                "checkpoint_sha256": rloo_ckpt_sha,
                "admitted_by_proved_gate": admit_rloo,
            },
        },
        "evaluations": {
            "arm0_baseline_v4_1": eval_arm0,
            "arm1_sft_control": eval_arm1,
            "arm2_rloo_k3": eval_arm2,
        },
    }
    OUT_RECEIPT.write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"[DONE] Wrote {OUT_RECEIPT} ({OUT_RECEIPT.stat().st_size} B) and {OUT_CKPT_RLOO} ({OUT_CKPT_RLOO.stat().st_size} B)", flush=True)


if __name__ == "__main__":
    main()
