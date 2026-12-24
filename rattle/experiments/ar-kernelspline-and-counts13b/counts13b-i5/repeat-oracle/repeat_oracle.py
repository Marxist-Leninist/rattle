#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Bounded, offline block-loop oracle for Counts decoder regression tests.

Input chunks are deltas from one assistant answer, not history snapshots.
The oracle never changes generated text, triggers network calls or loads a model.
"""
from bisect import bisect_left
from dataclasses import dataclass
import json
import re
import sys
import unicodedata

MAX_CASES = 128
MAX_JSON_BYTES = 4_194_304
MAX_CHUNKS = 64
MAX_CHARS = 262_144
MAX_BLOCKS = 192
MAX_TOKENS = 32_768
MAX_BLOCK_TOKENS = 2048
MIN_BLOCK_TOKENS = 20
BOUNDARY = -1  # Explicit fixture marker, NOT a token ID in the model.
PERIODS = (1, 2, 3)
CYCLES = 3
MIN_JACCARD_NUM = 4
MIN_JACCARD_DEN = 5
_WORDS = re.compile(r"\w+(?:['’-]\w+)*")
_BREAK = re.compile(r"(?:\r?\n[ \t]*\r?\n)(?:[ \t]*\r?\n)*")


@dataclass(frozen=True)
class Block:
    literal: object
    tokens: tuple
    shingles: frozenset
    first_chunk: int
    completed_chunk: int


def words(text):
    return tuple(_WORDS.findall(unicodedata.normalize("NFKC", text).casefold()))


def _block(literal, tokens, chunk_bounds, start, completion):
    if len(tokens) > MAX_BLOCK_TOKENS:
        raise ValueError("one block exceeds the oracle token bound; no silent truncation")
    shingles = frozenset(zip(tokens, tokens[1:], tokens[2:]))
    return Block(literal, tokens, shingles, bisect_left(chunk_bounds, start+1),
                 bisect_left(chunk_bounds, completion))


def parse_chunks(kind, chunks, *, final=True):
    """Keep incomplete paragraphs pending until delimiter or final output.

    Chunk offsets are zero-based. Text mode strips only block-framing whitespace
    for exact protected comparisons. Token mode requires explicit separators.
    """
    if not isinstance(chunks, list) or len(chunks) > MAX_CHUNKS:
        raise ValueError("chunk limit")
    if not isinstance(final, bool):
        raise ValueError("final must be boolean")
    if not chunks:
        return []
    bounds = []
    pos = 0
    blocks = []
    token_count = 0

    def append_block(block):
        nonlocal token_count
        token_count += len(block.tokens)
        if len(blocks) >= MAX_BLOCKS or token_count > MAX_TOKENS:
            raise ValueError("block or token cap exceeded; no silent truncation")
        blocks.append(block)

    if kind == "paragraph":
        for c in chunks:
            if not isinstance(c, str):
                raise ValueError("paragraph chunks must be strings")
            pos += len(c)
            bounds.append(pos)
        if pos > MAX_CHARS:
            raise ValueError("character limit")
        all_text = "".join(chunks)
        start = 0
        for m in _BREAK.finditer(all_text):
            literal = all_text[start:m.start()].strip()
            if literal:
                append_block(_block(literal, words(literal), bounds, start, m.end()))
            start = m.end()
        if final:
            literal = all_text[start:].strip()
            if literal:
                append_block(_block(literal, words(literal), bounds, start, len(all_text)))
    elif kind == "tokens":
        flat = []
        for c in chunks:
            if not isinstance(c, list) or any(type(v) is not int or v < BOUNDARY or v > 2**32-1 for v in c):
                raise ValueError("token chunks must contain uint32 IDs or -1 separators")
            pos += len(c)
            if pos > MAX_TOKENS + MAX_BLOCKS:
                raise ValueError("token/marker limit")
            bounds.append(pos)
            flat.extend(c)
        start = 0
        for i, val in enumerate(flat):
            if val == BOUNDARY:
                literal = tuple(flat[start:i])
                if literal:
                    append_block(_block(literal, literal, bounds, start, i+1))
                start = i+1
        if final:
            literal = tuple(flat[start:])
            if literal:
                append_block(_block(literal, literal, bounds, start, len(flat)))
    else:
        raise ValueError("kind must be paragraph or tokens")
    if len(blocks) > MAX_BLOCKS or sum(len(b.tokens) for b in blocks) > MAX_TOKENS:
        raise ValueError("block or token cap exceeded; no silent truncation")
    return blocks


def equivalent(a, b):
    """None if not similar; exact_normalized or near otherwise.

    Jaccard over lexical trigrams, deliberately independent of a model tokenizer.
    Identical short phrases are not long loops. Semantic paraphrases may escape.
    """
    if min(len(a.tokens), len(b.tokens)) < MIN_BLOCK_TOKENS:
        return None
    if a.tokens == b.tokens:
        return "exact_normalized"
    union = len(a.shingles | b.shingles)
    common = len(a.shingles & b.shingles)
    if union and MIN_JACCARD_DEN * common >= MIN_JACCARD_NUM * union:
        # Prevent tiny shingle sets in highly repetitive text from disguising
        # major length changes.
        if min(len(a.tokens), len(b.tokens)) * 5 >= max(len(a.tokens), len(b.tokens)) * 4:
            return "near"
    return None


def protected_blocks(blocks, protections, kind):
    """A trusted evaluation fixture may declare exact required text/token blocks.

    A quote in arbitrary model output cannot declare itself protected. Missing
    or changed literal blocks count as preservation failures and are not exempt.
    """
    covered, mismatches = set(), []
    for region in protections:
        start = region["start"]
        expected = region["literal"]
        if type(start) is not int or start < 0 or not expected:
            raise ValueError("invalid literal protection")
        if kind == "tokens":
            expected = [tuple(v) for v in expected]
        for offset, val in enumerate(expected):
            i = start + offset
            if i < len(blocks) and blocks[i].literal == val:
                covered.add(i)
            else:
                mismatches.append(i)
    return covered, sorted(set(mismatches))


def evaluate(kind, chunks, protections=(), *, final=True):
    blocks = parse_chunks(kind, chunks, final=final)
    protected, mismatches = protected_blocks(blocks, protections, kind)
    events = []
    start = 0
    while start < len(blocks):
        match = None
        for period in PERIODS:
            stop = start + CYCLES * period
            if stop > len(blocks):
                continue
            if all(i in protected for i in range(start, stop)):
                continue
            relations = []
            for cycle in range(1, CYCLES):
                for offset in range(period):
                    relations.append(equivalent(blocks[start+offset],
                                                 blocks[start+cycle*period+offset]))
            if all(relations):
                match = {
                    "start": start, "end_exclusive": stop, "period": period,
                    "cycles": CYCLES,
                    "kind": "near" if "near" in relations else "exact_normalized",
                    "first_chunk": blocks[start].first_chunk,
                    "detected_chunk": max(b.completed_chunk for b in blocks[start:stop]),
                    "cross_continue": (blocks[start].first_chunk !=
                                       max(b.completed_chunk for b in blocks[start:stop])),
                }
                break
        if match is None:
            start += 1
        else:
            events.append(match)
            start = match["end_exclusive"]
    return {
        "blocks": len(blocks), "events": events,
        "protected_blocks": sorted(protected),
        # Missing future blocks are not "corrupted quotes" during a partial turn;
        # only final evaluation reports preservation failures.
        "preservation_mismatches": mismatches if final else [],
    }


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: python3 repeat_oracle.py cases.json")
    with open(sys.argv[1], "rb") as f:
        raw = f.read(MAX_JSON_BYTES+1)
    if len(raw) > MAX_JSON_BYTES:
        raise ValueError("JSON input exceeds evaluation bound")
    cases = json.loads(raw)
    if not isinstance(cases, list) or len(cases) > MAX_CASES:
        raise ValueError("invalid case list or case cap exceeded")
    for case in cases:
        result = evaluate(case["kind"], case["chunks"], case.get("protections", ()))
        print(json.dumps({"name": case["name"], **result}, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
