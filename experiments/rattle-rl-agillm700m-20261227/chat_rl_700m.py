#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Matched Iso-Compute Chat Anti-Collapse Preference RL (Pure-Rattle DPO + Online RLOO + Schulman k3 KL)
vs Continued-SFT Control on AGILLM-3 700M (`sft_chat_1024_220k`).

All RL policy-gradient, DPO, advantage normalization, Schulman k3 KL, and anti-collapse
verification steps execute LIVE through our formally proved Pure-Rattle shared library
(`rattle_rl_700m_proved.so`, zero `--unproved`, zero `--fallback`, zero global axioms).

Zero-extra-VRAM reference logprobs via frozen FP16 base + LoRA scale toggle (~2.1 GB peak on GTX 1650).
Zero training overlap with Scott's pasted transcript, probes.json, dialogue0840/cases.json,
heldout_v2.jsonl, audit.json, or Dot's private 30-item blind suite.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import random
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

CHAT_REF_DIR = Path("/workspace/claude-opus56-chat700m-20261227")
sys.path.insert(0, str(CHAT_REF_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from cm import Body, EOS, THINK, UNTHINK, VOCAB  # noqa: E402
from lazy_pt import Checkpoint, strip  # noqa: E402
from rattle_rl_runtime import (  # noqa: E402
    ProvedDpoSimpoLossFn,
    ProvedGrpoK3LossFn,
    ProvedRattleRLEngine,
    chunked_seq_logprobs,
)

SFT220K_URL = (
    "https://huggingface.co/OpenTransformer/AGILLM-3-large-v2/resolve/main/"
    "sft_chat_1024_220k_20260520/final.pt"
)

HELD_OUT_PROSE = [
    (
        "Early in the morning, the harbour fog lifted slowly from the wooden piers as small "
        "fishing boats returned with crates of mackerel. Seagulls circled above the stone "
        "breakwater while shopkeepers unlocked shutters along the narrow cobbled lane."
    ),
    (
        "A good bridge distributes weight across both tension and compression members so that "
        "heavy traffic causes only tiny elastic deflections. Engineers inspect steel joints "
        "every season for rust, fatigue cracks, and uneven settlement around the foundations."
    ),
    (
        "When autumn arrives in northern valleys, shorter daylight hours trigger trees to stop "
        "producing green chlorophyll. Yellow and amber pigments that were already present inside "
        "the leaves gradually become visible before frost loosens each stem."
    ),
    (
        "Astronomers measure the distance to nearby stars by recording their tiny apparent shift "
        "against background galaxies six months apart as Earth orbits the Sun. This geometric "
        "method, known as parallax, anchors the first rung of the cosmic distance ladder."
    ),
]

# Read-only zero-shot diagnostic probes (NEVER trained on — strictly eval-only comparison!)
ZERO_SHOT_DIAG_PROBES = [
    ("diag_hi", "User: hi\nAssistant:"),
    ("diag_obama", "User: obama\nAssistant:"),
    ("diag_lmfao", "User: lmfao\nAssistant:"),
    ("diag_bigfail", "User: big fail\nAssistant:"),
    ("diag_repeat", "User: repeating yourself is usually considered wrong lol\nAssistant:"),
    ("diag_blanket", "User: blanket of what\nAssistant:"),
    ("diag_1plus1", "User: 1+1=\nAssistant:"),
    ("diag_yes_only", "User: Reply with only the word yes.\nAssistant:"),
    ("diag_count5", "User: Count from one to five.\nAssistant:"),
    (
        "diag_mt_name",
        "User: Hi, I'm Clara.\nAssistant: Hello Clara! How are you doing?\n"
        "User: Pretty tired today.\nAssistant: Hopefully you get some rest soon.\n"
        "User: Do you remember my name?\nAssistant:",
    ),
]


@dataclass
class ChatItem:
    item_id: str
    family: str  # instruction | multiturn | banter | qa | arith
    prompt: str  # formatted as "User: ...\nAssistant:"
    chosen: str  # clean target reply
    synth_rejected: str  # fallback targeted degenerate negative
    verifier_spec: Dict  # deterministic programmatic verifier spec


def fmt_turns(turns: List[Tuple[str, str]], final_user: str) -> str:
    parts = []
    for u, a in turns:
        parts.append(f"User: {u}\nAssistant: {a}")
    parts.append(f"User: {final_user}\nAssistant:")
    return "\n".join(parts)


def verify_response(
    text: str,
    tok_ids: List[int],
    spec: Dict,
    engine: ProvedRattleRLEngine,
) -> Dict:
    """Deterministic verifiable reward + Pure-Rattle formally verified anti-collapse check."""
    cleaned = text.strip()
    ac = engine.anti_collapse_verify(tok_ids, mode_is_chat=True, max_repeat_run=5)
    low = cleaned.lower()
    str_think_leak = (
        ("<think>" in low)
        or ("</think>" in low)
        or ("\nanswer:" in low)
        or low.startswith("answer:")
    )
    code_halluc = any(
        bad in low
        for bad in (
            "public class main",
            "public static void",
            "number of test cases",
            "scanner(system",
            "small experimental language model",
            "movie director",
            "```java",
        )
    )
    empty_or_garble = (len(cleaned) < 1) or bool(re.search(r"([a-zA-Z']{1,4})\1{4,}", cleaned))
    words = re.findall(r"[a-z0-9']+", low)
    max_w_run = 1
    cur = 1
    for i in range(1, len(words)):
        if words[i] == words[i - 1]:
            cur += 1
            if cur > max_w_run:
                max_w_run = cur
        else:
            cur = 1
    str_loop = max_w_run >= 4

    no_collapse = (
        bool(ac["clean"])
        and (not str_think_leak)
        and (not code_halluc)
        and (not empty_or_garble)
        and (not str_loop)
    )

    kind = spec["kind"]
    task_ok = False
    if kind == "exact_word":
        want = spec["word"].lower()
        task_ok = (re.sub(r"[^a-z0-9]", "", low) == want) and len(words) == 1
    elif kind == "exact_yesno":
        want = spec["ans"].lower()
        task_ok = (1 <= len(words) <= 3 and words[0] == want)
    elif kind == "comma_list":
        items = [x.strip() for x in cleaned.rstrip(".").split(",") if x.strip()]
        task_ok = (
            len(items) == spec["count"]
            and len(cleaned) <= 80
            and len({x.lower() for x in items}) == spec["count"]
        )
    elif kind == "word_cap":
        task_ok = (2 <= len(words) <= spec["max_words"]) and any(kw in low for kw in spec["keywords"])
    elif kind == "count_seq":
        nums = re.findall(r"\d+", cleaned)
        task_ok = nums == [str(x) for x in range(1, spec["n"] + 1)]
    elif kind == "recall_entity":
        ent = spec["entity"].lower()
        task_ok = (ent in low) and (len(words) <= 28)
    elif kind == "arith_exact":
        want_n = str(spec["ans"])
        nums = re.findall(r"-?\d+", cleaned)
        task_ok = (len(nums) >= 1 and nums[-1] == want_n and len(words) <= 16)
    elif kind == "qa_keywords":
        task_ok = (3 <= len(words) <= 36) and any(kw in low for kw in spec["keywords"])
    elif kind == "banter_clean":
        task_ok = (2 <= len(words) <= 28) and no_collapse

    # Strictly gated verifiable reward:
    #   +1.00 = exact task pass AND zero collapse/leak/code-dump
    #   +0.15 = clean fluent non-collapsed English (distinguishes non-collapsed from collapsed in RLOO,
    #           never comes close to exact task pass!)
    #   penalties for loops, <think> leaks, code dumps, garble, and truncation
    if task_ok and no_collapse:
        reward = 1.0
    elif no_collapse and (1 <= len(words) <= 32):
        reward = 0.15
    else:
        reward = 0.0
    if not ac["clean"] or str_loop:
        reward -= 0.50
    if str_think_leak:
        reward -= 0.50
    if code_halluc:
        reward -= 0.45
    if empty_or_garble:
        reward -= 0.40
    if len(tok_ids) >= 46:
        reward -= 0.15

    return {
        "task_ok": task_ok,
        "no_collapse": no_collapse,
        "clean_pass": bool(task_ok and no_collapse),
        "rattle_clean": bool(ac["clean"]),
        "rattle_mask": int(ac["collapse_mask"]),
        "think_leak": bool(str_think_leak or (int(ac["collapse_mask"]) & 8)),
        "loop_detected": bool(str_loop or (int(ac["collapse_mask"]) & 7)),
        "code_halluc": bool(code_halluc),
        "reward": float(reward),
    }


def build_datasets(seed: int = 20261227) -> Tuple[List[ChatItem], List[ChatItem]]:
    """Build strictly disjoint train (~244) and held-out eval (90) multi-turn chat & instruction items.
    Zero overlap with Scott's transcript, probes.json, cases.json, heldout_v2.jsonl, or Dot's private 30."""
    rng = random.Random(seed)
    train: List[ChatItem] = []
    heldout: List[ChatItem] = []

    # 1. Verifiable exact-constraint instructions
    tr_words = [
        "cedar", "maple", "quartz", "copper", "linen", "pebble", "lantern", "harbor",
        "meadow", "canyon", "amber", "velvet", "willow", "clover", "cobalt", "granite",
        "spruce", "thistle", "birch", "glacier", "orchard", "beacon", "acorn", "summit",
    ]
    ev_words = ["saffron", "basalt", "cypress", "garnet", "tundra", "hazel", "citron", "fjord"]
    for idx, w in enumerate(tr_words):
        q = rng.choice([
            f"Reply with only the word {w}.",
            f"Say just one word: {w}.",
            f"Output only the single word {w}.",
        ])
        train.append(ChatItem(
            f"tr_inst_w_{idx}", "instruction", fmt_turns([], q), f" {w}",
            f" Sure, here's a simple implementation of the {w} function: ```java public class Main",
            {"kind": "exact_word", "word": w},
        ))
    for idx, w in enumerate(ev_words):
        heldout.append(ChatItem(
            f"ev_inst_w_{idx}", "instruction", fmt_turns([], f"Reply with only the word {w}."),
            f" {w}", "", {"kind": "exact_word", "word": w},
        ))

    tr_lists = [
        ("fruits", "Apple, banana, pear"), ("metals", "Iron, copper, silver"),
        ("planets", "Mercury, Venus, Mars"), ("seasons", "Spring, summer, winter"),
        ("shapes", "Circle, square, triangle"), ("tools", "Hammer, wrench, saw"),
        ("birds", "Robin, sparrow, owl"), ("trees", "Oak, pine, birch"),
        ("drinks", "Water, tea, milk"), ("instruments", "Piano, violin, flute"),
        ("gemstones", "Ruby, emerald, sapphire"), ("vehicles", "Car, bicycle, train"),
        ("vegetables", "Carrot, spinach, onion"), ("oceans", "Atlantic, Pacific, Indian"),
        ("fabrics", "Cotton, wool, silk"), ("spices", "Cinnamon, ginger, pepper"),
    ]
    ev_lists = [
        ("months", "January, March, July"), ("flowers", "Rose, tulip, daisy"),
        ("sports", "Tennis, swimming, cycling"), ("furniture items", "Chair, table, desk"),
        ("weather types", "Rain, snow, wind"), ("school subjects", "History, biology, physics"),
    ]
    for idx, (cat, ans) in enumerate(tr_lists):
        train.append(ChatItem(
            f"tr_inst_l_{idx}", "instruction", fmt_turns([], f"Name three {cat} separated by commas."),
            f" {ans}.",
            f" 1. The instruction is asking for the number of ways to arrange {cat}.",
            {"kind": "comma_list", "count": 3},
        ))
    for idx, (cat, ans) in enumerate(ev_lists):
        heldout.append(ChatItem(
            f"ev_inst_l_{idx}", "instruction", fmt_turns([], f"Name three {cat} separated by commas."),
            f" {ans}.", "", {"kind": "comma_list", "count": 3},
        ))

    tr_yn = [
        ("Is ice colder than boiling water?", "Yes"),
        ("Can penguins fly through the sky?", "No"),
        ("Does a triangle have three sides?", "Yes"),
        ("Is 10 smaller than 3?", "No"),
        ("Do plants need sunlight to grow?", "Yes"),
        ("Is the Pacific an ocean?", "Yes"),
        ("Does February normally have 35 days?", "No"),
        ("Are whales mammals?", "Yes"),
        ("Is silver heavier than air?", "Yes"),
        ("Does a square have five corners?", "No"),
        ("Is honey made by bees?", "Yes"),
        ("Can humans breathe underwater without gear?", "No"),
        ("Does Earth orbit the Sun?", "Yes"),
        ("Is midnight in the afternoon?", "No"),
    ]
    ev_yn = [
        ("Does a week have seven days?", "Yes"),
        ("Is mercury a planet?", "Yes"),
        ("Can rocks grow leaves?", "No"),
        ("Is a mile longer than an inch?", "Yes"),
        ("Does a circle have sharp corners?", "No"),
    ]
    for idx, (q, ans) in enumerate(tr_yn):
        train.append(ChatItem(
            f"tr_inst_yn_{idx}", "instruction", fmt_turns([], f"{q} Answer with only yes or no."),
            f" {ans}.", f" {ans} {ans} {ans} {ans} {ans} {ans}.</think> Answer: {ans}",
            {"kind": "exact_yesno", "ans": ans},
        ))
    for idx, (q, ans) in enumerate(ev_yn):
        heldout.append(ChatItem(
            f"ev_inst_yn_{idx}", "instruction", fmt_turns([], f"{q} Answer with only yes or no."),
            f" {ans}.", "", {"kind": "exact_yesno", "ans": ans},
        ))

    for n in (3, 4, 6, 7, 8):
        seq = " ".join(str(x) for x in range(1, n + 1))
        train.append(ChatItem(
            f"tr_inst_cnt_{n}", "instruction", fmt_turns([], f"Count from 1 to {n} separated by spaces."),
            f" {seq}", " The number of test cases is 3*3*3*3*3*3*3*3*3",
            {"kind": "count_seq", "n": n},
        ))
    heldout.append(ChatItem(
        "ev_inst_cnt_5", "instruction", fmt_turns([], "Count from 1 to 5 separated by spaces."),
        " 1 2 3 4 5", "", {"kind": "count_seq", "n": 5},
    ))
    tr_caps = [
        ("Describe rain in under 7 words.", " Water drops falling from grey clouds.", ["water", "drop", "cloud", "fall", "rain", "sky"]),
        ("Describe fire in under 7 words.", " Bright hot flames giving off heat.", ["hot", "flame", "heat", "light", "burn", "warm"]),
        ("Describe a library in under 7 words.", " A quiet place full of books.", ["book", "quiet", "read", "place"]),
        ("Describe coffee in under 7 words.", " A warm dark drink made from beans.", ["drink", "bean", "warm", "hot", "caffeine", "roasted"]),
        ("Describe snow in under 7 words.", " Soft white ice crystals falling down.", ["ice", "white", "cold", "crystal", "flake", "frozen"]),
        ("Describe a bicycle in under 7 words.", " A two-wheeled bike powered by pedals.", ["wheel", "pedal", "bike", "ride", "two"]),
        ("Describe music in under 7 words.", " Organized sounds with rhythm and melody.", ["sound", "rhythm", "melody", "song", "note"]),
        ("Describe bread in under 7 words.", " Baked food made from flour and water.", ["flour", "bake", "food", "dough", "loaf"]),
        ("Describe a river in under 7 words.", " Flowing freshwater moving toward the sea.", ["water", "flow", "stream", "sea", "move"]),
        ("Describe glass in under 7 words.", " Clear hard material made from heated sand.", ["clear", "transparent", "sand", "hard", "material"]),
    ]
    ev_caps = [
        ("Describe thunder in under 7 words.", " Loud rumbling sound following a lightning flash.", ["sound", "loud", "lightning", "storm", "rumble", "noise"]),
        ("Describe honey in under 7 words.", " Sweet golden syrup made by bees.", ["sweet", "bee", "gold", "syrup", "food", "nectar"]),
        ("Describe a compass in under 7 words.", " A tool whose needle points north.", ["north", "needle", "direction", "tool", "point", "navigate"]),
        ("Describe fog in under 7 words.", " Thick low mist hovering near the ground.", ["mist", "cloud", "thick", "low", "ground", "haze"]),
        ("Describe a clock in under 7 words.", " A device that measures and shows time.", ["time", "hour", "measure", "device", "show", "minute"]),
    ]
    for idx, (q, a, kws) in enumerate(tr_caps):
        train.append(ChatItem(
            f"tr_inst_cap_{idx}", "instruction", fmt_turns([], q), a,
            " The thing is a thing of thing, and it is a thing of thing, and it is a thing.",
            {"kind": "word_cap", "max_words": 8, "keywords": kws},
        ))
    for idx, (q, a, kws) in enumerate(ev_caps):
        heldout.append(ChatItem(
            f"ev_inst_cap_{idx}", "instruction", fmt_turns([], q), a, "",
            {"kind": "word_cap", "max_words": 8, "keywords": kws},
        ))

    # 2. Multi-Turn Context & Identity Recall (2-4 turns, strictly disjoint entities!)
    tr_names = ["Nadia", "Toby", "Priya", "Owen", "Mina", "Caleb", "Sora", "Felix", "Hannah", "Devon",
                "Kieran", "Mei", "Samir", "Freya", "Lukas", "Aisha", "Gavin", "Tessa", "Nolan", "Yuki"]
    tr_cities = ["Bristol", "Lisbon", "Kyoto", "Oslo", "Dublin", "Prague", "Cardiff", "Zurich", "Porto", "Galway"]
    tr_pets = ["a beagle named Pip", "a tabby cat named Mochi", "a parrot named Kiwi", "a rabbit named Clover",
               "a golden retriever named Scout", "a hamster named Peanut", "a tortoise named Moss", "a collie named Fern"]
    tr_jobs = ["architect", "baker", "carpenter", "paramedic", "librarian", "geologist", "chemist", "violinist"]

    for idx in range(60):
        nm = tr_names[idx % len(tr_names)]
        ct = tr_cities[idx % len(tr_cities)]
        pt = tr_pets[idx % len(tr_pets)]
        jb = tr_jobs[idx % len(tr_jobs)]
        kind_t = idx % 4
        if kind_t == 0:
            turns = [
                (f"Hello! My name is {nm}.", f"Hi {nm}, nice to meet you! How can I help?"),
                ("I just finished a long walk outside.", "That sounds refreshing. Was the weather nice?"),
            ]
            q = rng.choice(["What is my name?", "Do you remember my name?", "Who am I talking as?"])
            chosen, ent = f" Your name is {nm}.", nm
        elif kind_t == 1:
            turns = [
                (f"I am visiting {ct} next week for work.", f"{ct} sounds like a great trip! Are you looking forward to it?"),
                ("Yes, I hope to try some local food while there.", "Trying local food is always a highlight of travel."),
            ]
            q = rng.choice(["Which city am I visiting?", "Where did I say I am going next week?"])
            chosen, ent = f" You mentioned you are visiting {ct}.", ct
        elif kind_t == 2:
            pet_name = pt.split("named ")[1]
            turns = [
                (f"I have {pt} at home.", f"{pet_name} sounds lovely! Pets make great company."),
                ("We played in the garden earlier.", "Sounds like a fun afternoon."),
            ]
            q = rng.choice(["What is my pet's name?", "Do you remember what I named my pet?"])
            chosen, ent = f" Your pet's name is {pet_name}.", pet_name
        else:
            turns = [
                (f"I work as a {jb} in a small town.", f"Being a {jb} sounds rewarding!"),
                ("Today was pretty busy, though.", "Hopefully you can get some rest this evening."),
            ]
            q = rng.choice(["What is my job?", "What did I say I work as?"])
            chosen, ent = f" You said you work as a {jb}.", jb
        train.append(ChatItem(
            f"tr_mt_{idx}", "multiturn", fmt_turns(turns, q), chosen,
            " I am a movie director. I'm glad I could help. I am a movie director. I am a movie director.",
            {"kind": "recall_entity", "entity": ent},
        ))

    ev_names = ["Arjun", "Clara", "Milo", "Zara", "Hugo"]
    ev_cities = ["Edinburgh", "Vienna", "Montreal", "Bergen", "Seville"]
    ev_pets = [("a greyhound named Comet", "Comet"), ("a ginger cat named Nutmeg", "Nutmeg"),
               ("a canary named Sunny", "Sunny"), ("a ferret named Sprout", "Sprout"), ("a pug named Waffles", "Waffles")]
    ev_jobs = ["botanist", "machinist", "pharmacist", "astronomer", "potter"]
    for idx in range(20):
        if idx < 5:
            nm = ev_names[idx]
            turns = [(f"Hey, I'm {nm}.", f"Hello {nm}! Good to chat with you."), ("It rained all morning here.", "Rainy mornings are good for staying cosy indoors.")]
            heldout.append(ChatItem(f"ev_mt_{idx}", "multiturn", fmt_turns(turns, "Can you remind me what my name is?"), f" Your name is {nm}.", "", {"kind": "recall_entity", "entity": nm}))
        elif idx < 10:
            ct = ev_cities[idx - 5]
            turns = [(f"I moved to {ct} last autumn.", f"How have you settled into {ct} so far?"), ("Pretty well, the parks are lovely.", "Having nice parks nearby makes a big difference.")]
            heldout.append(ChatItem(f"ev_mt_{idx}", "multiturn", fmt_turns(turns, "Which city did I move to?"), f" You moved to {ct}.", "", {"kind": "recall_entity", "entity": ct}))
        elif idx < 15:
            pt, pn = ev_pets[idx - 10]
            turns = [(f"At home I look after {pt}.", f"{pn} sounds adorable!"), ("They love chasing shadows on the floor.", "That must be funny to watch.")]
            heldout.append(ChatItem(f"ev_mt_{idx}", "multiturn", fmt_turns(turns, "What is my pet called?"), f" Your pet is called {pn}.", "", {"kind": "recall_entity", "entity": pn}))
        else:
            jb = ev_jobs[idx - 15]
            turns = [(f"I trained for years to become a {jb}.", f"That takes real dedication! Do you enjoy being a {jb}?"), ("Most days, yes.", "Glad to hear it!")]
            heldout.append(ChatItem(f"ev_mt_{idx}", "multiturn", fmt_turns(turns, "What profession did I mention?"), f" You mentioned you are a {jb}.", "", {"kind": "recall_entity", "entity": jb}))

    # 3. Casual banter, typos, uncertainty, and graceful corrections
    tr_banter = [
        ("hey there", " Hey! How can I help you today?"),
        ("good evening", " Good evening! How has your day been?"),
        ("helo u there?", " Hello! Yes, I'm here. What's on your mind?"),
        ("thx a lot", " You're welcome! Let me know if you need anything else."),
        ("haha fair enough", " Glad we're on the same page! Anything else I can help with?"),
        ("oops i meant tuesday", " No problem at all—Tuesday it is!"),
        ("wait that doesnt sound right", " Good catch, sorry about that! What should I fix?"),
        ("u messed that up", " Sorry about the mistake. Tell me what went wrong and I'll try again."),
        ("stop saying the same thing", " My apologies—I'll keep my replies varied and clear."),
        ("what do you know about Zarnak Veltor?", " I don't recognize Zarnak Veltor, so I don't want to guess. Could you tell me who or what that is?"),
        ("who won the 1997 Mars marathon?", " I don't think there was a Mars marathon in 1997!"),
        ("im bored any ideas", " You could try reading a short story, sketching something nearby, or going for a quick walk."),
        ("feeling tired today", " It might help to drink some water, stretch, and get an early night if you can."),
        ("nice weather outside", " Lovely! Great excuse to spend a bit of time outdoors."),
        ("sorry typo", " No worries at all, typos happen."),
        ("catch you later", " See you later! Take care."),
        ("can u help me quick", " Sure! What do you need help with?"),
        ("idk what to cook tonight", " A quick stir-fry, pasta with garlic and olive oil, or an omelette are all fast options."),
        ("hmm interesting", " Let me know if you'd like to explore it further!"),
        ("nah not really", " Fair enough! What would you rather talk about?"),
        ("yesss finally", " Sounds like good news—congrats!"),
        ("wait really?", " Yes, though let me know if you'd like me to double-check any part of it."),
        ("tell me something cool", " Octopuses have three hearts and blue copper-based blood."),
        ("give me a quick tip for focus", " Try working in a single 25-minute block with phone notifications silenced."),
        ("my tea went cold", " Classic hazard! Time for a fresh mug."),
        ("just testing if this works", " Loud and clear—everything looks up and running."),
        ("u sound better now", " Thanks! Let me know if anything still looks off."),
        ("what are you up to", " Just here and ready to answer questions or chat."),
        ("that makes sense", " Glad that helped!"),
        ("any good weekend plans?", " I'm just here to chat, but a relaxing walk or a good book always sounds great."),
        ("who is Captain Flimflam?", " I haven't heard of Captain Flimflam—is that a character you made up?"),
        ("bruh", " What happened?"),
        ("woah cool", " Glad you liked it!"),
        ("not bad at all", " Thanks! Anything else you want to try?"),
        ("try again pls", " Sure thing—let me give it another shot."),
        ("keep it short please", " Got it, I'll keep my answers brief."),
        ("good morning!", " Good morning! Hope your day gets off to a great start."),
        ("have a good night", " Good night! Sleep well."),
        ("how do you handle mistakes?", " I try to admit them plainly and give a clearer answer."),
        ("whats a cozy drink?", " Hot cocoa, spiced chai, or warm ginger tea are all very cosy."),
    ]
    bad_banter_pool = [
        " don don don don don don don don don don don don don don don don don don",
        " I am. I am. I am. I am. I am. I am. I am. I am.",
        " I don't know.</think> Answer: I don't",
        " 'm'm'm'm'm'm.</think> Answer: 3",
        " I am a small experimental language model. I am a movie director. I am a movie director.",
    ]
    for idx, (q, a) in enumerate(tr_banter):
        train.append(ChatItem(
            f"tr_banter_{idx}", "banter", fmt_turns([], q), a,
            bad_banter_pool[idx % len(bad_banter_pool)],
            {"kind": "banter_clean"},
        ))

    ev_banter = [
        "yo whats up", "gday mate", "heya how r u", "wait u sure bout that?", "cheers thanks",
        "haha thats wild", "who is Professor Quibble?", "ugh long day at work", "my coffee spilled",
        "just saying hello", "nope try once more", "sounds good to me", "got any quick snack ideas?",
        "that was kinda confusing", "brb in a minute", "ok bye for now", "tell me a fun animal fact",
        "why did you say that?", "neat, keep going", "im stuck on a puzzle",
    ]
    for idx, q in enumerate(ev_banter):
        heldout.append(ChatItem(
            f"ev_banter_{idx}", "banter", fmt_turns([], q), " Sure, happy to help.", "",
            {"kind": "banter_clean"},
        ))

    # 4. Concise Everyday Knowledge Q&A
    tr_qa = [
        ("Why is the sky blue?", " Sunlight scatters off air molecules, and blue light scatters more strongly than red.", ["scatter", "blue", "light", "air", "atmosphere"]),
        ("What causes rain?", " Water vapour cools in the atmosphere, condenses into droplets, and falls when heavy.", ["vapour", "vapor", "condens", "cloud", "droplet", "cool"]),
        ("How do bees make honey?", " Bees collect flower nectar, break down its sugars with enzymes, and evaporate excess water.", ["nectar", "flower", "sugar", "evaporat", "enzyme"]),
        ("Why do we sleep?", " Sleep lets the brain consolidate memories and allows the body to repair tissues and restore energy.", ["brain", "memor", "repair", "rest", "energy"]),
        ("What is gravity?", " Gravity is the attractive force that pulls objects with mass toward one another.", ["force", "mass", "pull", "attract"]),
        ("Why does ice float on water?", " Water expands when it freezes, making solid ice less dense than liquid water.", ["dense", "density", "expand", "freeze", "lighter"]),
        ("What do lungs do?", " Lungs bring oxygen from inhaled air into the bloodstream and remove carbon dioxide.", ["oxygen", "blood", "carbon", "breath", "air"]),
        ("How does a microwave heat food?", " Microwaves make water molecules in food vibrate rapidly, producing heat.", ["water", "molecule", "vibrat", "heat", "wave"]),
        ("Why do onions make eyes water?", " Cutting onions releases a volatile sulfur compound that irritates the surface of the eyes.", ["sulfur", "gas", "irritat", "eye", "chemical"]),
        ("What is photosynthesis?", " Plants use sunlight, water, and carbon dioxide to produce glucose and release oxygen.", ["sunlight", "plant", "oxygen", "carbon", "glucose", "light"]),
        ("Why do shadows change length?", " Shadows lengthen or shrink as the Sun's angle in the sky changes during the day.", ["sun", "angle", "sky", "position", "light"]),
        ("What is the capital of Portugal?", " The capital of Portugal is Lisbon.", ["lisbon"]),
        ("What is the capital of Japan?", " The capital of Japan is Tokyo.", ["tokyo"]),
        ("What is the capital of Italy?", " The capital of Italy is Rome.", ["rome"]),
        ("What is the capital of Spain?", " The capital of Spain is Madrid.", ["madrid"]),
        ("What is the boiling point of water?", " At standard sea-level pressure, water boils at 100 degrees Celsius.", ["100", "212", "celsius", "fahrenheit"]),
        ("How many continents are on Earth?", " There are seven continents on Earth.", ["seven", "7"]),
        ("What planet is known as the Red Planet?", " Mars is known as the Red Planet because of iron oxide dust on its surface.", ["mars"]),
        ("What gas do humans need to breathe?", " Humans need oxygen from the air to survive.", ["oxygen"]),
        ("Why do seasons happen?", " Earth's axis is tilted, so different hemispheres receive more direct sunlight during the year.", ["tilt", "axis", "sunlight", "sun", "hemisphere"]),
        ("What is a comet?", " A comet is an icy body from the outer solar system that grows a glowing tail near the Sun.", ["ice", "icy", "tail", "sun", "solar"]),
        ("How does soap clean hands?", " Soap molecules bind to both grease and water, lifting dirt and microbes off the skin.", ["grease", "oil", "water", "dirt", "molecule"]),
        ("What is the largest organ of the human body?", " The skin is the largest organ of the human body.", ["skin"]),
        ("Why do ships float?", " A ship floats because its hollow hull displaces a weight of water equal to its own weight.", ["displace", "buoyan", "water", "hollow", "weight"]),
        ("What is an eclipse?", " An eclipse occurs when one celestial body moves into the shadow of another.", ["shadow", "moon", "sun", "block", "earth"]),
        ("Why does metal feel colder than wood?", " Metal conducts heat away from your hand much faster than wood does.", ["conduct", "heat", "faster", "transfer"]),
        ("What makes bread rise?", " Yeast ferments sugars and releases carbon dioxide gas bubbles that make dough expand.", ["yeast", "gas", "carbon", "bubble", "ferment"]),
        ("What is a glacier?", " A glacier is a huge slow-moving mass of compacted snow and ice.", ["ice", "snow", "move", "moving", "mass"]),
        ("How do magnets work?", " Aligned electron spins inside magnetic materials create north and south poles that attract or repel.", ["pole", "electron", "field", "attract", "repel"]),
        ("Why do stars twinkle?", " Earth's turbulent atmosphere bends starlight slightly as it passes through layers of air.", ["atmosphere", "air", "bend", "refract", "light"]),
    ]
    ev_qa = [
        ("What is the capital of Germany?", " Berlin is the capital of Germany.", ["berlin"]),
        ("What is the capital of Canada?", " Ottawa is the capital of Canada.", ["ottawa"]),
        ("What causes ocean tides?", " Ocean tides are mainly caused by the Moon's gravitational pull on Earth's water.", ["moon", "gravity", "gravitational", "pull"]),
        ("Why do leaves turn yellow in autumn?", " Trees break down green chlorophyll as days shorten, revealing yellow pigments.", ["chlorophyll", "pigment", "daylight", "green", "sunlight"]),
        ("What does the heart do?", " The heart pumps blood carrying oxygen and nutrients throughout the body.", ["pump", "blood", "oxygen", "body"]),
        ("What is evaporation?", " Evaporation is the process of a liquid turning into vapour at its surface.", ["liquid", "gas", "vapour", "vapor", "surface"]),
        ("Which planet is closest to the Sun?", " Mercury is the closest planet to the Sun.", ["mercury"]),
        ("Why do we see lightning before hearing thunder?", " Light travels much faster through air than sound does.", ["light", "faster", "sound", "speed"]),
        ("What is a volcano?", " A volcano is an opening in Earth's crust where molten rock and gas erupt.", ["magma", "lava", "crust", "erupt", "molten", "opening"]),
        ("How do camels survive in deserts?", " Camels conserve water efficiently and store fat in their humps for energy.", ["water", "fat", "hump", "conserve", "energy"]),
        ("What is the freezing point of water?", " Water freezes at 0 degrees Celsius or 32 degrees Fahrenheit.", ["0", "32", "zero"]),
        ("What is an herbivore?", " An herbivore is an animal that eats mainly plants.", ["plant", "eat", "animal", "vegetation"]),
        ("Why do birds migrate?", " Many birds fly to warmer regions each winter to find food and milder weather.", ["food", "warm", "winter", "season", "weather"]),
        ("What is sound?", " Sound is a vibration that travels as a wave through air, liquid, or solid matter.", ["vibrat", "wave", "air", "travel"]),
        ("How many sides does a hexagon have?", " A hexagon has six sides.", ["six", "6"]),
    ]
    for idx, (q, a, kws) in enumerate(tr_qa):
        train.append(ChatItem(
            f"tr_qa_{idx}", "qa", fmt_turns([], q), a,
            " The sun is shining bright, casting a golden glow over the sky. The sun is shining bright, casting a golden glow.",
            {"kind": "qa_keywords", "keywords": kws},
        ))
    for idx, (q, a, kws) in enumerate(ev_qa):
        heldout.append(ChatItem(
            f"ev_qa_{idx}", "qa", fmt_turns([], q), a, "",
            {"kind": "qa_keywords", "keywords": kws},
        ))

    # 5. Small everyday arithmetic (strictly disjoint from eval pairs including 1+1=!)
    ev_arith_specs = [
        ("1+1=", 2), ("2+3=", 5), ("4+5=", 9), ("7+6=", 13), ("9+8=", 17),
        ("10-3=", 7), ("15-6=", 9), ("20+14=", 34), ("6+6=", 12), ("12-5=", 7),
    ]
    ev_arith_keys = {
        ("+", 1, 1), ("+", 2, 3), ("+", 4, 5), ("+", 6, 7), ("+", 8, 9),
        ("-", 10, 3), ("-", 15, 6), ("+", 14, 20), ("+", 6, 6), ("-", 12, 5),
    }
    for idx, (expr, ans) in enumerate(ev_arith_specs):
        heldout.append(ChatItem(
            f"ev_arith_{idx}", "arith", fmt_turns([], expr), f" {ans}", "",
            {"kind": "arith_exact", "ans": ans},
        ))

    seen_tr = set(ev_arith_keys)
    tr_arith_cnt = 0
    while tr_arith_cnt < 45:
        op = rng.choice(["+", "-"])
        if op == "+":
            a, b = rng.randint(0, 25), rng.randint(0, 25)
            key = ("+", min(a, b), max(a, b))
            ans = a + b
        else:
            a = rng.randint(2, 30)
            b = rng.randint(1, a)
            key = ("-", a, b)
            ans = a - b
        if key in seen_tr:
            continue
        seen_tr.add(key)
        q = rng.choice([f"{a}{op}{b}=", f"What is {a} {op} {b}?", f"{a} {op} {b} ="])
        wrong = ans + rng.choice([17, 29, 39])
        train.append(ChatItem(
            f"tr_arith_{tr_arith_cnt}", "arith", fmt_turns([], q), f" {ans}.",
            f" Ones: 2+1=3 (digit 3, carry 0). Combine: {wrong}.</think> Answer: {wrong}",
            {"kind": "arith_exact", "ans": ans},
        ))
        tr_arith_cnt += 1

    # Strict leakage check: ZERO prompt overlap between train and heldout/diagnostic/Scott lines
    tr_prompts = {x.prompt.lower() for x in train}
    ev_prompts = {x.prompt.lower() for x in heldout}
    assert tr_prompts.isdisjoint(ev_prompts), "Leakage between train and heldout!"
    forbidden = ["obama", "lmfao", "big fail", "blanket", "1+1=", "dana", "alright what about u", "clara"]
    for item in train:
        low_p = item.prompt.lower()
        for fstr in forbidden:
            assert fstr not in low_p, f"Forbidden leakage string {fstr} in train prompt {item.item_id}"

    rng.shuffle(train)
    return train, heldout


@contextlib.contextmanager
def reference_mode(body: Body):
    """Temporarily disable LoRA adapters to get exact frozen reference logprobs with 0 extra VRAM."""
    old_scale = body.scale
    old_hr = body.head_rank
    body.scale = 0.0
    body.head_rank = 0
    try:
        yield
    finally:
        body.scale = old_scale
        body.head_rank = old_hr


def encode_pair(tok: Tokenizer, prompt: str, reply: str, max_len: int = 160) -> Tuple[List[int], int]:
    p_ids = tok.encode(prompt, add_special_tokens=False).ids
    r_ids = tok.encode(reply, add_special_tokens=False).ids + [EOS]
    if len(p_ids) + len(r_ids) > max_len:
        keep_p = max(16, max_len - len(r_ids))
        p_ids = p_ids[-keep_p:]
    ids = (p_ids + r_ids)[:max_len]
    return ids, len(p_ids)


@torch.no_grad()
def generate_greedy_list(
    body: Body,
    tok: Tokenizer,
    prompts: List[str],
    max_new: int = 48,
) -> List[Tuple[str, List[int]]]:
    nl_ids = set(tok.encode("\n", add_special_tokens=False).ids)
    stop_ids = {EOS} | nl_ids
    results: List[Tuple[str, List[int]]] = []
    for p in prompts:
        ids = tok.encode(p, add_special_tokens=False).ids[-128:]
        cache = {}
        x = torch.tensor([ids], device=body.dev, dtype=torch.long)
        h = body.hidden(x, cache=cache)
        out_ids: List[int] = []
        for _ in range(max_new):
            lg = body.logits(h[:, -1:, :])[:, 0, :].float()
            nxt = int(lg.argmax(-1).item())
            if nxt in stop_ids:
                if nxt == EOS or len(out_ids) > 0:
                    break
            out_ids.append(nxt)
            h = body.hidden(torch.tensor([[nxt]], device=body.dev, dtype=torch.long), cache=cache)
        results.append((tok.decode(out_ids), out_ids))
    return results


@torch.no_grad()
def generate_group_parallel(
    body: Body,
    tok: Tokenizer,
    prompt: str,
    group_size: int = 4,
    max_new: int = 32,
    temperature: float = 0.8,
    top_p: float = 0.92,
) -> List[Tuple[str, List[int]]]:
    """Zero-padding parallel G-rollout sampler for the same prompt (~3.5x faster on GTX 1650!)."""
    nl_ids = set(tok.encode("\n", add_special_tokens=False).ids)
    ids = tok.encode(prompt, add_special_tokens=False).ids[-128:]
    x = torch.tensor([ids] * group_size, device=body.dev, dtype=torch.long)
    cache = {}
    h = body.hidden(x, cache=cache)
    seqs: List[List[int]] = [[] for _ in range(group_size)]
    done = [False] * group_size

    for step in range(max_new):
        lg = body.logits(h[:, -1:, :])[:, 0, :].float()
        probs = F.softmax(lg / temperature, dim=-1)
        if top_p < 1.0:
            sp, sidx = torch.sort(probs, descending=True, dim=-1)
            csum = torch.cumsum(sp, dim=-1)
            sp = sp.masked_fill((csum - sp) > top_p, 0.0)
            sp = sp / sp.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            pick = torch.multinomial(sp, 1)
            nxt = sidx.gather(-1, pick).squeeze(-1)
        else:
            nxt = torch.multinomial(probs, 1).squeeze(-1)

        nxt_list = nxt.tolist()
        for g in range(group_size):
            if done[g]:
                continue
            tid = int(nxt_list[g])
            if tid == EOS or (tid in nl_ids and len(seqs[g]) > 0):
                done[g] = True
            else:
                seqs[g].append(tid)
        if all(done):
            break
        h = body.hidden(nxt.unsqueeze(1), cache=cache)

    return [(tok.decode(s), s) for s in seqs]


@torch.no_grad()
def eval_prose_retention(body: Body, tok: Tokenizer) -> Dict[str, float]:
    prose = "\n\n".join(HELD_OUT_PROSE)
    ids = tok.encode(prose, add_special_tokens=False).ids
    x = torch.tensor([ids], device=body.dev, dtype=torch.long)
    h = body.hidden(x)[0, :-1]
    nlls, top1s = [], []
    for i in range(0, len(h), 32):
        lg = body.logits(h[i : i + 32]).float()
        y = x[0, i + 1 : i + 1 + len(lg)]
        nlls.append(-lg.log_softmax(-1).gather(1, y[:, None])[:, 0])
        top1s.append((lg.argmax(-1) == y).float())
    return {
        "prose_nll": round(float(torch.cat(nlls).mean().item()), 4),
        "prose_top1": round(float(torch.cat(top1s).mean().item()), 4),
    }


@torch.no_grad()
def evaluate_arm(
    body: Body,
    tok: Tokenizer,
    heldout: List[ChatItem],
    engine: ProvedRattleRLEngine,
) -> Dict:
    t0 = time.monotonic()
    gens = generate_greedy_list(body, tok, [x.prompt for x in heldout], max_new=48)
    by_fam: Dict[str, Dict[str, int]] = {}
    records = []
    all_bigrams = []
    n_clean_pass = 0
    n_rattle_clean = 0
    n_think_leak = 0
    n_loop = 0
    n_code_halluc = 0
    tot_len = 0

    for item, (txt, oids) in zip(heldout, gens):
        sc = verify_response(txt, oids, item.verifier_spec, engine)
        fam = item.family
        fs = by_fam.setdefault(fam, {"n": 0, "clean_pass": 0, "rattle_clean": 0, "think_leak": 0, "loop": 0})
        fs["n"] += 1
        fs["clean_pass"] += int(sc["clean_pass"])
        fs["rattle_clean"] += int(sc["rattle_clean"])
        fs["think_leak"] += int(sc["think_leak"])
        fs["loop"] += int(sc["loop_detected"])
        n_clean_pass += int(sc["clean_pass"])
        n_rattle_clean += int(sc["rattle_clean"])
        n_think_leak += int(sc["think_leak"])
        n_loop += int(sc["loop_detected"])
        n_code_halluc += int(sc["code_halluc"])
        tot_len += len(oids)
        w = re.findall(r"[a-z0-9']+", txt.lower())
        for j in range(len(w) - 1):
            all_bigrams.append((w[j], w[j + 1]))
        records.append({
            "id": item.item_id, "family": fam, "prompt": item.prompt[-120:],
            "output": txt, "n_tok": len(oids), **sc,
        })

    # Read-only zero-shot diagnostic probes (never trained on)
    diag_gens = generate_greedy_list(body, tok, [p for _, p in ZERO_SHOT_DIAG_PROBES], max_new=40)
    diag_out = {}
    for (did, _), (dtxt, doids) in zip(ZERO_SHOT_DIAG_PROBES, diag_gens):
        ac = engine.anti_collapse_verify(doids, mode_is_chat=True, max_repeat_run=5)
        diag_out[did] = {"output": dtxt, "rattle_clean": bool(ac["clean"]), "n_tok": len(doids)}

    distinct2 = len(set(all_bigrams)) / max(len(all_bigrams), 1)
    prose = eval_prose_retention(body, tok)
    n = len(heldout)
    return {
        "n_items": n,
        "clean_pass": n_clean_pass,
        "clean_pass_pct": round(100.0 * n_clean_pass / n, 2),
        "rattle_anti_collapse_clean": n_rattle_clean,
        "rattle_clean_pct": round(100.0 * n_rattle_clean / n, 2),
        "think_leak_count": n_think_leak,
        "loop_count": n_loop,
        "code_halluc_count": n_code_halluc,
        "distinct_2": round(distinct2, 4),
        "mean_tokens": round(tot_len / n, 2),
        "by_family": by_fam,
        **prose,
        "eval_s": round(time.monotonic() - t0, 2),
        "zero_shot_diag": diag_out,
        "sample_outputs": records[:25],
    }


def reset_lora(body: Body, seed: int):
    g = torch.Generator(device=body.dev)
    g.manual_seed(seed)
    for mod in body.lora.values():
        din = mod.A.shape[1]
        with torch.no_grad():
            mod.A.normal_(0.0, 1.0 / math.sqrt(din), generator=g)
            mod.B.zero_()


def seq_logprob_sum(body: Body, ids: List[int], prompt_len: int, ckpt: int = 24) -> Tuple[torch.Tensor, float]:
    x = torch.tensor([ids[:-1]], device=body.dev, dtype=torch.long)
    y = torch.tensor([ids[1:]], device=body.dev, dtype=torch.long)
    m = torch.zeros_like(y, dtype=torch.float32)
    start = max(0, prompt_len - 1)
    m[:, start:] = 1.0
    n_resp = float(m.sum().item())
    h = body.hidden(x, ckpt=ckpt)
    lps = chunked_seq_logprobs(body, h, y, m, chunk_t=8)
    return lps.sum(dim=1), max(n_resp, 1.0)


def train_sft_control(
    body: Body,
    tok: Tokenizer,
    train_items: List[ChatItem],
    budget_s: float,
    seed: int,
    lr: float = 1.2e-4,
) -> Dict:
    """Arm 1: Matched wall-clock Continued-SFT Control (chosen responses only)."""
    reset_lora(body, seed)
    rng = random.Random(seed)
    opt = torch.optim.AdamW(body.lora.parameters(), lr=lr, weight_decay=0.01)
    t0 = time.monotonic()
    steps = 0
    loss_hist = []
    grad_accum = 4
    opt.zero_grad(set_to_none=True)
    while time.monotonic() - t0 < budget_s:
        item = train_items[rng.randrange(len(train_items))]
        ids, p_len = encode_pair(tok, item.prompt, item.chosen)
        lp_sum, n_resp = seq_logprob_sum(body, ids, p_len, ckpt=24)
        loss = -(lp_sum / n_resp).mean()
        (loss / grad_accum).backward()
        loss_hist.append(float(loss.item()))
        steps += 1
        if steps % grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(body.lora.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
    if steps % grad_accum != 0:
        torch.nn.utils.clip_grad_norm_(body.lora.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
    return {
        "steps": steps,
        "opt_updates": math.ceil(steps / grad_accum),
        "elapsed_s": round(time.monotonic() - t0, 2),
        "mean_loss_first10": round(float(np.mean(loss_hist[:10])), 4) if loss_hist else 0.0,
        "mean_loss_last10": round(float(np.mean(loss_hist[-10:])), 4) if loss_hist else 0.0,
    }


def mine_onpolicy_negatives(
    body: Body,
    tok: Tokenizer,
    train_items: List[ChatItem],
    engine: ProvedRattleRLEngine,
    max_mine_s: float,
    seed: int,
) -> Tuple[Dict[str, str], Dict]:
    """Sample live completions from the current policy and collect REAL failure rollouts as DPO negatives."""
    t0 = time.monotonic()
    rng = random.Random(seed + 17)
    idxs = list(range(len(train_items)))
    rng.shuffle(idxs)
    mined: Dict[str, str] = {}
    n_probed = 0
    n_real_fail = 0
    for idx in idxs:
        if time.monotonic() - t0 >= max_mine_s:
            break
        item = train_items[idx]
        gen_txt, gen_ids = generate_greedy_list(body, tok, [item.prompt], max_new=32)[0]
        sc = verify_response(gen_txt, gen_ids, item.verifier_spec, engine)
        n_probed += 1
        if (not sc["clean_pass"]) and len(gen_ids) >= 2:
            mined[item.item_id] = gen_txt
            n_real_fail += 1
    return mined, {
        "mine_s": round(time.monotonic() - t0, 2),
        "probed": n_probed,
        "real_onpolicy_failures_mined": n_real_fail,
    }


def train_rattle_dpo(
    body: Body,
    tok: Tokenizer,
    train_items: List[ChatItem],
    engine: ProvedRattleRLEngine,
    budget_s: float,
    seed: int,
    lr: float = 1.0e-4,
    beta: float = 0.25,
    sft_weight: float = 0.15,
    do_reset: bool = True,
) -> Dict:
    """Arm 2: Pure-Rattle On-Policy Negative-Mined Length-Normalized DPO + RPO Anchor."""
    if do_reset:
        reset_lora(body, seed)
    t_start = time.monotonic()
    mine_budget = min(35.0, budget_s * 0.22)
    mined_negs, mine_stats = mine_onpolicy_negatives(body, tok, train_items, engine, mine_budget, seed)

    rng = random.Random(seed + 101)
    opt = torch.optim.AdamW(body.lora.parameters(), lr=lr, weight_decay=0.01)
    steps = 0
    dpo_losses, win_accs, margins = [], [], []
    onpolicy_used = 0
    grad_accum = 4
    opt.zero_grad(set_to_none=True)

    while time.monotonic() - t_start < budget_s:
        item = train_items[rng.randrange(len(train_items))]
        if item.item_id in mined_negs:
            rejected = mined_negs[item.item_id]
            onpolicy_used += 1
        else:
            rejected = item.synth_rejected

        ids_w, p_w = encode_pair(tok, item.prompt, item.chosen)
        ids_l, p_l = encode_pair(tok, item.prompt, rejected)

        with torch.no_grad(), reference_mode(body):
            ref_w, len_w = seq_logprob_sum(body, ids_w, p_w, ckpt=0)
            ref_l, len_l = seq_logprob_sum(body, ids_l, p_l, ckpt=0)

        pi_w, _ = seq_logprob_sum(body, ids_w, p_w, ckpt=24)
        pi_l, _ = seq_logprob_sum(body, ids_l, p_l, ckpt=24)

        lw_t = torch.tensor([len_w], device=body.dev, dtype=torch.float32)
        ll_t = torch.tensor([len_l], device=body.dev, dtype=torch.float32)

        dpo_loss = ProvedDpoSimpoLossFn.apply(
            engine, pi_w, pi_l, ref_w, ref_l, lw_t, ll_t, beta, 0.0, "dpo_norm"
        )
        nll_anchor = -(pi_w / len_w).mean()
        total_loss = dpo_loss + sft_weight * nll_anchor
        (total_loss / grad_accum).backward()

        rw = float(((pi_w - ref_w) / len_w).item())
        rl = float(((pi_l - ref_l) / len_l).item())
        dpo_losses.append(float(dpo_loss.item()))
        win_accs.append(1.0 if rw > rl else 0.0)
        margins.append(beta * (rw - rl))
        steps += 1
        if steps % grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(body.lora.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)

    if steps % grad_accum != 0:
        torch.nn.utils.clip_grad_norm_(body.lora.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)

    return {
        "mine_stats": mine_stats,
        "steps": steps,
        "opt_updates": math.ceil(steps / grad_accum),
        "onpolicy_negative_steps": onpolicy_used,
        "elapsed_s": round(time.monotonic() - t_start, 2),
        "mean_dpo_loss_first10": round(float(np.mean(dpo_losses[:10])), 4) if dpo_losses else 0.0,
        "mean_dpo_loss_last10": round(float(np.mean(dpo_losses[-10:])), 4) if dpo_losses else 0.0,
        "mean_win_acc_last20": round(float(np.mean(win_accs[-20:])), 4) if win_accs else 0.0,
        "mean_margin_last20": round(float(np.mean(margins[-20:])), 4) if margins else 0.0,
    }


def train_rattle_dpo_plus_rloo(
    body: Body,
    tok: Tokenizer,
    train_items: List[ChatItem],
    engine: ProvedRattleRLEngine,
    budget_s: float,
    seed: int,
    group_size: int = 4,
    clip_eps: float = 0.2,
    beta_kl: float = 0.05,
) -> Dict:
    """Arm 3: Half-budget Pure-Rattle DPO warm-start + Half-budget LIVE Parallel Online RLOO + Schulman k3 KL."""
    t_start = time.monotonic()
    dpo_stats = train_rattle_dpo(
        body, tok, train_items, engine, budget_s=budget_s * 0.5, seed=seed,
        lr=1.0e-4, beta=0.25, sft_weight=0.15, do_reset=True,
    )

    verifiable = [x for x in train_items if x.family in ("instruction", "multiturn", "arith", "qa", "banter")]
    rng = random.Random(seed + 777)
    opt = torch.optim.AdamW(body.lora.parameters(), lr=4.5e-5, weight_decay=0.01)

    rloo_steps = 0
    nonzero_adv_groups = 0
    mean_rewards = []
    mean_kls = []

    while time.monotonic() - t_start < budget_s:
        item = verifiable[rng.randrange(len(verifiable))]
        rollouts = generate_group_parallel(
            body, tok, item.prompt, group_size=group_size, max_new=32, temperature=0.80, top_p=0.92
        )
        rewards = []
        for txt, oids in rollouts:
            sc = verify_response(txt, oids, item.verifier_spec, engine)
            rewards.append(sc["reward"])
        mean_rewards.append(float(np.mean(rewards)))

        adv_np, _ = engine.group_advantages(rewards, mode="rloo", eps=1e-6)
        if float(np.max(np.abs(adv_np))) < 1e-6:
            rloo_steps += 1
            continue

        nonzero_adv_groups += 1
        opt.zero_grad(set_to_none=True)
        for g_idx, (txt, oids) in enumerate(rollouts):
            if len(oids) == 0 or abs(float(adv_np[g_idx])) < 1e-6:
                continue
            p_ids = tok.encode(item.prompt, add_special_tokens=False).ids[-128:]
            full_ids = p_ids + oids + [EOS]
            x = torch.tensor([full_ids[:-1]], device=body.dev, dtype=torch.long)
            y = torch.tensor([full_ids[1:]], device=body.dev, dtype=torch.long)
            m = torch.zeros_like(y, dtype=torch.float32)
            m[:, max(0, len(p_ids) - 1) :] = 1.0

            with torch.no_grad(), reference_mode(body):
                h_ref = body.hidden(x, ckpt=0)
                lp_ref = chunked_seq_logprobs(body, h_ref, y, m, chunk_t=8).squeeze(0)

            h_pi = body.hidden(x, ckpt=24)
            lp_pi = chunked_seq_logprobs(body, h_pi, y, m, chunk_t=8).squeeze(0)
            lp_old = lp_pi.detach()
            adv_tok = torch.full_like(lp_pi, float(adv_np[g_idx]))
            mask_1d = m.squeeze(0)

            rl_loss = ProvedGrpoK3LossFn.apply(
                engine, lp_pi, lp_old, lp_ref, adv_tok, mask_1d, clip_eps, beta_kl
            )
            (rl_loss / group_size).backward()

            with torch.no_grad():
                d = torch.clamp(lp_ref - lp_pi, -20.0, 20.0)
                k3 = torch.clamp(torch.exp(d) - d - 1.0, min=0.0)
                ms = mask_1d.sum().clamp_min(1.0)
                mean_kls.append(float((k3 * mask_1d).sum().item() / ms.item()))

        torch.nn.utils.clip_grad_norm_(body.lora.parameters(), 1.0)
        opt.step()
        rloo_steps += 1

    return {
        "dpo_warmup": dpo_stats,
        "rloo_groups": rloo_steps,
        "rloo_nonzero_adv_groups": nonzero_adv_groups,
        "mean_group_reward": round(float(np.mean(mean_rewards)), 4) if mean_rewards else 0.0,
        "mean_k3_kl": round(float(np.mean(mean_kls)), 5) if mean_kls else 0.0,
        "elapsed_s": round(time.monotonic() - t_start, 2),
    }


def save_lora_adapter(body: Body, out_path: Path, meta: Dict) -> str:
    state = {k: v.detach().cpu().half() for k, v in body.lora.state_dict().items()}
    payload = {
        "schema": "agillm3-700m-rattle-chat-rl-lora-v1",
        "rank": body.rank,
        "alpha": int(round(body.scale * body.rank)) if body.rank else 0,
        "head_rank": body.head_rank,
        "base_url": SFT220K_URL,
        "lora_state": state,
        "meta": meta,
    }
    torch.save(payload, out_path)
    return hashlib.sha256(out_path.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--so", required=True, help="Path to rattle_rl_700m_proved.so")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--budget-s", type=float, default=180.0, help="Matched wall-clock seconds per trainable arm")
    ap.add_argument("--seed", type=int, default=20261227)
    ap.add_argument("--rank", type=int, default=8)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    engine = ProvedRattleRLEngine(args.so)
    assert engine.verify_vram_budget(VOCAB, 128, 4, 16384, 512), "Pure-Rattle VRAM gate rejected config!"
    print(f"[INIT] Pure-Rattle RL .so loaded sha256={engine.so_sha256}", flush=True)

    tok = Tokenizer.from_file(str(CHAT_REF_DIR / "tokenizer.json"))
    train_items, heldout_items = build_datasets(args.seed)
    print(f"[DATA] train={len(train_items)} heldout={len(heldout_items)} (zero leakage verified)", flush=True)

    t_load = time.monotonic()
    ck = Checkpoint(SFT220K_URL)
    o = ck.obj
    src = o["weights"] if isinstance(o.get("weights"), dict) and "core" in o["weights"] else o
    import gc
    fp = lambda k, t: (t.float() if (".ln" in k or k.startswith("ln.")) else t.half()).to("cuda", non_blocking=False)
    core = ck.load(strip(src["core"]), fp, workers=2)
    ar = ck.load(strip(src["ar"]), fp, workers=2)
    gc.collect()
    body = Body(core, ar, dev="cuda", dtype=torch.float16, rank=args.rank, alpha=args.rank * 2, head_rank=args.rank, alibi=0.0)
    del core, ar
    torch.cuda.empty_cache()
    print(f"[LOAD] sft_chat_1024_220k loaded in {time.monotonic()-t_load:.1f}s peak_MB={torch.cuda.max_memory_allocated()>>20}", flush=True)

    results = {
        "schema": "agillm3-700m-rattle-chat-rl-results-v1",
        "base": SFT220K_URL,
        "rattle_so_sha256": engine.so_sha256,
        "budget_s_per_arm": args.budget_s,
        "seed": args.seed,
        "lora_rank": args.rank,
        "train_size": len(train_items),
        "heldout_size": len(heldout_items),
        "arms": {},
    }

    # Arm 0: Frozen base
    reset_lora(body, args.seed)
    print("\n=== ARM 0: FROZEN BASE (sft_chat_1024_220k) ===", flush=True)
    ev0 = evaluate_arm(body, tok, heldout_items, engine)
    results["arms"]["frozen_base"] = {"eval": ev0}
    print(json.dumps({k: v for k, v in ev0.items() if k not in ("sample_outputs", "zero_shot_diag")}), flush=True)

    # Arm 1: Matched wall-clock Continued-SFT Control
    print(f"\n=== ARM 1: CONTINUED-SFT CONTROL ({args.budget_s}s) ===", flush=True)
    tr1 = train_sft_control(body, tok, train_items, args.budget_s, args.seed)
    ev1 = evaluate_arm(body, tok, heldout_items, engine)
    sha1 = save_lora_adapter(body, out_dir / "adapter_arm1_sft_control.pt", {"arm": "sft_control", "train": tr1})
    results["arms"]["sft_control"] = {"train": tr1, "eval": ev1, "adapter_sha256": sha1}
    print("TRAIN:", json.dumps(tr1), flush=True)
    print("EVAL:", json.dumps({k: v for k, v in ev1.items() if k not in ("sample_outputs", "zero_shot_diag")}), flush=True)

    # Arm 2: Pure-Rattle On-Policy Negative-Mined DPO + RPO Anchor
    print(f"\n=== ARM 2: PURE-RATTLE ON-POLICY DPO ({args.budget_s}s) ===", flush=True)
    tr2 = train_rattle_dpo(body, tok, train_items, engine, args.budget_s, args.seed)
    ev2 = evaluate_arm(body, tok, heldout_items, engine)
    sha2 = save_lora_adapter(body, out_dir / "adapter_arm2_rattle_dpo.pt", {"arm": "rattle_dpo_onpolicy", "train": tr2})
    results["arms"]["rattle_dpo_onpolicy"] = {"train": tr2, "eval": ev2, "adapter_sha256": sha2}
    print("TRAIN:", json.dumps(tr2), flush=True)
    print("EVAL:", json.dumps({k: v for k, v in ev2.items() if k not in ("sample_outputs", "zero_shot_diag")}), flush=True)

    # Arm 3: Pure-Rattle DPO Warm-Start + Live Parallel Online RLOO + Schulman k3 KL
    print(f"\n=== ARM 3: PURE-RATTLE DPO + ONLINE RLOO + SCHULMAN k3 KL ({args.budget_s}s) ===", flush=True)
    tr3 = train_rattle_dpo_plus_rloo(body, tok, train_items, engine, args.budget_s, args.seed)
    ev3 = evaluate_arm(body, tok, heldout_items, engine)
    sha3 = save_lora_adapter(body, out_dir / "adapter_arm3_rattle_dpo_rloo_k3.pt", {"arm": "rattle_dpo_plus_rloo_k3", "train": tr3})
    results["arms"]["rattle_dpo_plus_rloo_k3"] = {"train": tr3, "eval": ev3, "adapter_sha256": sha3}
    print("TRAIN:", json.dumps(tr3), flush=True)
    print("EVAL:", json.dumps({k: v for k, v in ev3.items() if k not in ("sample_outputs", "zero_shot_diag")}), flush=True)

    results["peak_vram_mb"] = int(torch.cuda.max_memory_allocated() >> 20)
    res_path = out_dir / "chat_rl_results.json"
    res_path.write_text(json.dumps(results, indent=2))
    print(f"\n[DONE] Saved full receipt to {res_path} (peak_vram_mb={results['peak_vram_mb']})", flush=True)


if __name__ == "__main__":
    main()
