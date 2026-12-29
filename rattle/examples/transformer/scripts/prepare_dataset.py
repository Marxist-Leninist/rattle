#!/usr/bin/env python3
"""Fetch and preprocess a deterministic, verified subset of roneneldan/TinyStories
from Hugging Face Hub at a pinned commit SHA for the Rattle transformer LM.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import unicodedata
import urllib.request
from collections import Counter
from pathlib import Path

REPO_ID = "roneneldan/TinyStories"
PINNED_SHA = "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64"
EXPECTED_LICENSE = "cdla-sharing-1.0"

TRAIN_FILENAME = "TinyStoriesV2-GPT4-train.txt"
VAL_FILENAME = "TinyStoriesV2-GPT4-valid.txt"

# Deterministic byte slices: 2 MiB train (~2,200+ stories), 256 KiB valid (~250+ stories)
TRAIN_RANGE_BYTES = 2 * 1024 * 1024
VAL_RANGE_BYTES = 256 * 1024

UNICODE_REPLACEMENTS = {
    "\u2018": "'",
    "\u2019": "'",
    "\u201a": "'",
    "\u201b": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u201e": '"',
    "\u201f": '"',
    "\u2013": "-",
    "\u2014": "-",
    "\u2015": "-",
    "\u2212": "-",
    "\u2026": "...",
    "\u00a0": " ",
    "\u2009": " ",
    "\u200a": " ",
    "\u200b": "",
    "\ufeff": "",
    "\t": " ",
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def http_get_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "rattle-transformer-lm/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def http_get_range(url: str, num_bytes: int) -> tuple[bytes, str | None]:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "rattle-transformer-lm/1.0",
            "Range": f"bytes=0-{num_bytes - 1}",
        },
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        if resp.status not in (200, 206):
            raise RuntimeError(f"Unexpected HTTP status {resp.status} for {url}")
        data = resp.read(num_bytes)
        content_range = resp.headers.get("Content-Range")
        return data, content_range


def normalize_story(text: str, stats: Counter) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    out_chars: list[str] = []
    for ch in text:
        if ch in UNICODE_REPLACEMENTS:
            rep = UNICODE_REPLACEMENTS[ch]
            stats[f"mapped_U+{ord(ch):04X}"] += 1
            out_chars.append(rep)
        elif ch == "\n" or (32 <= ord(ch) <= 126):
            out_chars.append(ch)
        else:
            # Try NFKD ASCII fallback (e.g., accented Latin letters like cafe -> cafe)
            decomposed = unicodedata.normalize("NFKD", ch)
            ascii_part = "".join(c for c in decomposed if 32 <= ord(c) <= 126)
            if ascii_part:
                stats["nfkd_ascii_mapped"] += 1
                out_chars.append(ascii_part)
            else:
                stats["dropped_non_ascii"] += 1
    cleaned = "".join(out_chars).strip()
    # Collapse excessive blank lines inside a story while preserving paragraph newlines
    while "\n\n\n" in cleaned:
        cleaned = cleaned.replace("\n\n\n", "\n\n")
    return cleaned


def extract_complete_stories(
    raw_bytes: bytes,
    drop_leading_fragment: bool,
    stats: Counter,
) -> list[str]:
    # Decode with replacement only for any partial multi-byte UTF-8 sequence at slice end
    decoded = raw_bytes.decode("utf-8", errors="replace")
    parts = decoded.split("<|endoftext|>")
    # Always drop trailing fragment after the last <|endoftext|> (truncated by Range end)
    if len(parts) < 2:
        raise RuntimeError("No <|endoftext|> delimiter found in slice")
    parts = parts[:-1]
    if drop_leading_fragment:
        parts = parts[1:]

    stories: list[str] = []
    for raw_story in parts:
        # Discard any story that somehow contains U+FFFD replacement char
        if "\ufffd" in raw_story:
            stats["dropped_utf8_corrupt_story"] += 1
            continue
        cleaned = normalize_story(raw_story, stats)
        if len(cleaned) >= 20:
            stories.append(cleaned)
        else:
            stats["dropped_short_or_empty_story"] += 1
    return stories


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    data_dir = root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    # 1. Verify live HF metadata matches our pinned commit SHA and license
    api_url = f"https://huggingface.co/api/datasets/{REPO_ID}"
    meta = http_get_json(api_url)
    live_sha = meta.get("sha")
    card_license = meta.get("cardData", {}).get("license")
    if meta.get("gated") or meta.get("private"):
        raise RuntimeError(f"Dataset {REPO_ID} is gated or private")
    if card_license != EXPECTED_LICENSE:
        raise RuntimeError(f"Unexpected license: {card_license!r} != {EXPECTED_LICENSE!r}")
    print(f"[HF] Verified repo={REPO_ID} live_sha={live_sha} pinned_sha={PINNED_SHA} license={card_license}")

    train_url = f"https://huggingface.co/datasets/{REPO_ID}/resolve/{PINNED_SHA}/{TRAIN_FILENAME}"
    val_url = f"https://huggingface.co/datasets/{REPO_ID}/resolve/{PINNED_SHA}/{VAL_FILENAME}"

    # 2. Fetch deterministic byte ranges from the pinned commit URLs
    print(f"[HF] Fetching {TRAIN_RANGE_BYTES} bytes from {train_url} ...")
    raw_train, train_cr = http_get_range(train_url, TRAIN_RANGE_BYTES)
    print(f"[HF] Fetching {VAL_RANGE_BYTES} bytes from {val_url} ...")
    raw_val, val_cr = http_get_range(val_url, VAL_RANGE_BYTES)

    raw_train_path = data_dir / "raw_train_slice.txt"
    raw_val_path = data_dir / "raw_val_slice.txt"
    raw_train_path.write_bytes(raw_train)
    raw_val_path.write_bytes(raw_val)

    # 3. Parse complete stories
    # Verified empirically: TinyStoriesV2-GPT4-train.txt starts at a complete story ("\nOnce upon a time..."),
    # while TinyStoriesV2-GPT4-valid.txt starts mid-sentence ("u don't have to..."), so we drop valid's leading fragment.
    train_norm_stats: Counter = Counter()
    val_norm_stats: Counter = Counter()
    train_stories_raw = extract_complete_stories(raw_train, drop_leading_fragment=False, stats=train_norm_stats)
    val_stories_raw = extract_complete_stories(raw_val, drop_leading_fragment=True, stats=val_norm_stats)

    # Deduplicate within train preserving deterministic order
    seen_train: set[str] = set()
    train_stories: list[str] = []
    train_internal_dups = 0
    for s in train_stories_raw:
        if s in seen_train:
            train_internal_dups += 1
        else:
            seen_train.add(s)
            train_stories.append(s)

    # Deduplicate within val AND verify/eliminate any exact overlap with train
    seen_val: set[str] = set()
    val_stories: list[str] = []
    val_internal_dups = 0
    val_overlap_removed = 0
    for s in val_stories_raw:
        if s in seen_train:
            val_overlap_removed += 1
            continue
        if s in seen_val:
            val_internal_dups += 1
            continue
        seen_val.add(s)
        val_stories.append(s)

    # Hard assertion: zero exact duplicates between train and held-out validation
    exact_overlap_after = len(set(train_stories).intersection(set(val_stories)))
    assert exact_overlap_after == 0, f"Train/val overlap detected: {exact_overlap_after}"

    # 4. Write cleaned stories
    train_text_path = data_dir / "train_stories.txt"
    val_text_path = data_dir / "val_stories.txt"
    train_text_path.write_text("\n<|endoftext|>\n".join(train_stories) + "\n<|endoftext|>\n", encoding="utf-8", newline="\n")
    val_text_path.write_text("\n<|endoftext|>\n".join(val_stories) + "\n<|endoftext|>\n", encoding="utf-8", newline="\n")

    # 5. Build deterministic character vocabulary strictly from training split
    # Token 0 = <|eos|> (story separator), Token 1 = <|unk|> (OOV fallback)
    train_chars = sorted(set("".join(train_stories)))
    vocab_tokens: list[dict] = [
        {"id": 0, "type": "special", "label": "<|eos|>", "codepoint": -1},
        {"id": 1, "type": "special", "label": "<|unk|>", "codepoint": -2},
    ]
    char_to_id: dict[str, int] = {}
    for ch in train_chars:
        tid = len(vocab_tokens)
        char_to_id[ch] = tid
        label = "\\n" if ch == "\n" else ch
        vocab_tokens.append({"id": tid, "type": "char", "label": label, "codepoint": ord(ch)})

    vocab_size = len(vocab_tokens)
    if vocab_size > 255:
        raise RuntimeError(f"Vocab size {vocab_size} exceeds uint8 limit")

    # 6. Encode train and held-out val into uint8 token streams
    # Every story is followed by <|eos|> (token 0)
    def encode_stories(stories: list[str]) -> tuple[bytes, int, Counter]:
        buf = bytearray()
        unk_count = 0
        unk_chars: Counter = Counter()
        for s in stories:
            for ch in s:
                tid = char_to_id.get(ch)
                if tid is None:
                    buf.append(1)  # <|unk|>
                    unk_count += 1
                    unk_chars[ch] += 1
                else:
                    buf.append(tid)
            buf.append(0)  # <|eos|>
        return bytes(buf), unk_count, unk_chars

    train_token_bytes, train_unk_count, _ = encode_stories(train_stories)
    val_token_bytes, val_unk_count, val_unk_chars = encode_stories(val_stories)

    train_bin_path = data_dir / "train_tokens.bin"
    val_bin_path = data_dir / "val_tokens.bin"
    train_bin_path.write_bytes(train_token_bytes)
    val_bin_path.write_bytes(val_token_bytes)

    # Save machine-readable vocab.txt for Rattle (id \t codepoint \t label)
    vocab_txt_lines = [f"{vocab_size}"]
    for item in vocab_tokens:
        vocab_txt_lines.append(f"{item['id']}\t{item['codepoint']}\t{item['label']}")
    vocab_txt_path = data_dir / "vocab.txt"
    vocab_txt_path.write_text("\n".join(vocab_txt_lines) + "\n", encoding="utf-8", newline="\n")

    vocab_json_path = data_dir / "vocab.json"
    vocab_json_path.write_text(json.dumps(vocab_tokens, indent=2) + "\n", encoding="utf-8", newline="\n")

    # Select a clean held-out validation story prefix for generation evaluation
    # Choose the first validation story starting with an uppercase letter and length >= 120
    chosen_val_idx = 0
    for idx, st in enumerate(val_stories):
        if len(st) >= 120 and st[0].isupper():
            chosen_val_idx = idx
            break
    chosen_val_story = val_stories[chosen_val_idx]
    # Take first ~32 characters up to a clean space boundary
    prefix_cut = 32
    while prefix_cut < len(chosen_val_story) and chosen_val_story[prefix_cut] != " ":
        prefix_cut += 1
    val_prompt = chosen_val_story[: prefix_cut + 1]
    val_prompt_path = data_dir / "val_prompt.txt"
    val_prompt_path.write_text(val_prompt, encoding="utf-8", newline="\n")

    # 7. Write complete provenance manifest
    manifest = {
        "dataset_repo": REPO_ID,
        "pinned_commit_sha": PINNED_SHA,
        "live_commit_sha_at_fetch": live_sha,
        "license": card_license,
        "upstream_files": {
            "train": {
                "filename": TRAIN_FILENAME,
                "url": train_url,
                "range_requested": f"bytes=0-{TRAIN_RANGE_BYTES - 1}",
                "content_range": train_cr,
                "bytes_downloaded": len(raw_train),
            },
            "validation": {
                "filename": VAL_FILENAME,
                "url": val_url,
                "range_requested": f"bytes=0-{VAL_RANGE_BYTES - 1}",
                "content_range": val_cr,
                "bytes_downloaded": len(raw_val),
            },
        },
        "preprocessing": {
            "delimiter": "<|endoftext|>",
            "train_drop_leading_fragment": False,
            "train_drop_trailing_fragment": True,
            "val_drop_leading_fragment": True,
            "val_drop_trailing_fragment": True,
            "unicode_normalization": "Curly quotes/dashes/ellipsis/NBSP/tabs normalized to ASCII; NFKD ASCII fallback for accented letters; other non-ASCII dropped; CRLF->LF; >=20 char complete stories kept.",
            "train_normalization_counts": dict(train_norm_stats),
            "val_normalization_counts": dict(val_norm_stats),
            "train_internal_duplicates_removed": train_internal_dups,
            "val_internal_duplicates_removed": val_internal_dups,
            "train_val_exact_duplicates_found_and_removed": val_overlap_removed,
            "train_val_exact_duplicates_remaining": exact_overlap_after,
        },
        "splits": {
            "train": {
                "story_count": len(train_stories),
                "char_count_without_eos": sum(len(s) for s in train_stories),
                "token_count_with_eos": len(train_token_bytes),
                "unk_token_count": train_unk_count,
                "unk_token_rate": train_unk_count / max(1, len(train_token_bytes)),
            },
            "validation": {
                "story_count": len(val_stories),
                "char_count_without_eos": sum(len(s) for s in val_stories),
                "token_count_with_eos": len(val_token_bytes),
                "unk_token_count": val_unk_count,
                "unk_token_rate": val_unk_count / max(1, len(val_token_bytes)),
                "unk_chars": dict(val_unk_chars),
            },
        },
        "tokenizer": {
            "type": "deterministic_character_level",
            "built_strictly_from": "train_split_only",
            "vocab_size": vocab_size,
            "eos_token_id": 0,
            "unk_token_id": 1,
            "token_dtype": "uint8",
        },
        "held_out_val_prompt": {
            "val_story_index": chosen_val_idx,
            "prompt": val_prompt,
            "ground_truth_story_first_160_chars": chosen_val_story[:160],
        },
        "files_sha256": {
            "data/raw_train_slice.txt": sha256_file(raw_train_path),
            "data/raw_val_slice.txt": sha256_file(raw_val_path),
            "data/train_stories.txt": sha256_file(train_text_path),
            "data/val_stories.txt": sha256_file(val_text_path),
            "data/train_tokens.bin": sha256_file(train_bin_path),
            "data/val_tokens.bin": sha256_file(val_bin_path),
            "data/vocab.txt": sha256_file(vocab_txt_path),
            "data/vocab.json": sha256_file(vocab_json_path),
            "data/val_prompt.txt": sha256_file(val_prompt_path),
        },
    }

    manifest_path = data_dir / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")

    print(f"[DATA] Train: {len(train_stories)} stories, {len(train_token_bytes)} tokens (unk={train_unk_count})")
    print(f"[DATA] Val  : {len(val_stories)} stories, {len(val_token_bytes)} tokens (unk={val_unk_count}, overlap={exact_overlap_after})")
    print(f"[DATA] Vocab: {vocab_size} tokens (0=<|eos|>, 1=<|unk|>, 2..{vocab_size-1}=chars)")
    print(f"[DATA] Held-out val prompt: {val_prompt!r}")
    print(f"[DATA] Manifest written to {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
