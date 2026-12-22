#!/usr/bin/env python3
"""Reproducible multi-domain benchmark harness for Rattle Compression Suite (RCMP v1).

Compares:
  - Open-source compressors (lz4, gzip, libdeflate, zstd, bzip2, brotli, xz, 7z PPMd, zpaq)
  - Fork's current Rattle zlib (`faster` variant, levels 6 & 10)
  - Pure-Rust `rcmp` (`lzrc`, `bwt`, `cm`, `auto`)
  - Native Rattle `rattle-rcmp` (`lzrc`, `bwt`, `cm`)

Every run verifies SHA-256 round-trip integrity on decompressed bytes.
"""
import argparse
import hashlib
import json
import pathlib
import shutil
import subprocess
import tempfile
import time


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def bench_pipe(raw: bytes, enc_cmd: list[str], dec_cmd: list[str]) -> dict:
    orig = len(raw)
    sha = sha256_bytes(raw)
    t0 = time.perf_counter()
    p_enc = subprocess.run(enc_cmd, input=raw, capture_output=True, check=True)
    enc_s = time.perf_counter() - t0
    comp = p_enc.stdout

    t1 = time.perf_counter()
    p_dec = subprocess.run(dec_cmd, input=comp, capture_output=True, check=True)
    dec_s = time.perf_counter() - t1
    if sha256_bytes(p_dec.stdout) != sha:
        raise RuntimeError(f"SHA-256 mismatch for {' '.join(enc_cmd)}")
    return {
        "orig": orig,
        "comp": len(comp),
        "ratio": round(orig / max(len(comp), 1), 3),
        "pct": round(100.0 * len(comp) / max(orig, 1), 2),
        "enc_s": round(enc_s, 4),
        "dec_s": round(dec_s, 4),
        "enc_mbs": round((orig / 1e6) / max(enc_s, 1e-9), 2),
        "dec_mbs": round((orig / 1e6) / max(dec_s, 1e-9), 2),
        "comp_sha256": sha256_bytes(comp),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus-dir", required=True)
    ap.add_argument("--rust-bin", required=True)
    ap.add_argument("--rattle-bin", default=None)
    ap.add_argument("--rattle-zlib-comp", default=None)
    ap.add_argument("--rattle-zlib-decomp", default=None)
    ap.add_argument("--baseline-os-json", default=None)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    corpus = pathlib.Path(args.corpus_dir)
    files = ["code_4m.txt", "english_docs.txt", "structured_2m.txt", "elf_binary_2m.bin"]
    results = {
        "corpus": {},
        "codecs": {},
    }

    if args.baseline_os_json and pathlib.Path(args.baseline_os_json).exists():
        base_os = json.loads(pathlib.Path(args.baseline_os_json).read_text())
        for fn in files:
            for codec_name, row in base_os.get(fn, {}).items():
                results["codecs"].setdefault(codec_name, {})[fn] = row

    for fn in files:
        raw = (corpus / fn).read_bytes()
        results["corpus"][fn] = {"bytes": len(raw), "sha256": sha256_bytes(raw)}

        if args.rattle_zlib_comp and args.rattle_zlib_decomp:
            for lvl in ["6", "10"]:
                label = f"rattle-zlib -{lvl}"
                results["codecs"].setdefault(label, {})[fn] = bench_pipe(
                    raw, [args.rattle_zlib_comp, lvl], [args.rattle_zlib_decomp]
                )

        for mode in ["lzrc", "bwt", "cm"]:
            label = f"rcmp-rust ({mode})"
            row = bench_pipe(raw, [args.rust_bin, "c", mode], [args.rust_bin, "d"])
            results["codecs"].setdefault(label, {})[fn] = row
            print(f"{label:22s} {fn:18s} {row['comp']:9d} B ({row['pct']:5.2f}%) enc={row['enc_mbs']:5.2f} dec={row['dec_mbs']:5.2f} MB/s")

        if args.rattle_bin:
            for mode in ["lzrc", "bwt", "cm"]:
                label = f"rcmp-rattle ({mode})"
                row = bench_pipe(raw, [args.rattle_bin, "c", mode], [args.rattle_bin, "d"])
                rust_sha = results["codecs"][f"rcmp-rust ({mode})"][fn]["comp_sha256"]
                if row["comp_sha256"] != rust_sha:
                    raise RuntimeError(f"Wire-parity mismatch on {fn} mode={mode}: rattle != rust!")
                row["wire_parity_with_rust"] = True
                results["codecs"].setdefault(label, {})[fn] = row
                print(f"{label:22s} {fn:18s} {row['comp']:9d} B ({row['pct']:5.2f}%) enc={row['enc_mbs']:5.2f} dec={row['dec_mbs']:5.2f} MB/s [BIT-EXACT]")

    # Compute auto (best of lzrc/bwt/cm per file)
    for impl in (["rcmp-rust", "rcmp-rattle"] if args.rattle_bin else ["rcmp-rust"]):
        label = f"{impl} (auto)"
        for fn in files:
            cands = [(results["codecs"][f"{impl} ({m})"][fn]["comp"], m) for m in ["lzrc", "bwt", "cm"]]
            best_comp, best_m = min(cands)
            base_row = dict(results["codecs"][f"{impl} ({best_m})"][fn])
            base_row["chosen_mode"] = best_m
            results["codecs"].setdefault(label, {})[fn] = base_row

    # Compute totals
    totals = {}
    tot_orig = sum(results["corpus"][fn]["bytes"] for fn in files)
    for codec_name, per_file in results["codecs"].items():
        if all(fn in per_file for fn in files):
            tot_comp = sum(per_file[fn]["comp"] for fn in files)
            totals[codec_name] = {
                "orig": tot_orig,
                "comp": tot_comp,
                "pct": round(100.0 * tot_comp / tot_orig, 2),
                "ratio": round(tot_orig / tot_comp, 3),
            }
    results["totals"] = dict(sorted(totals.items(), key=lambda kv: kv[1]["comp"]))

    pathlib.Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(args.out_json).write_text(json.dumps(results, indent=2))
    print("\n=== TOTALS (sorted by compressed size) ===")
    for name, t in results["totals"].items():
        print(f"  {name:24s} {t['comp']:9d} / {t['orig']} B ({t['pct']:5.2f}%, {t['ratio']:5.3f}x)")


if __name__ == "__main__":
    main()
