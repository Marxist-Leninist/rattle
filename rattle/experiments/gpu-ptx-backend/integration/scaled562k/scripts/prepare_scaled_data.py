# SPDX-License-Identifier: Apache-2.0
import glob, hashlib, json, os, random, struct
from pathlib import Path

T = 256
WIN = T + 1  # 257

def collect_files(patterns, min_bytes=2048):
    seen = set()
    files = []
    for pat in patterns:
        for p in sorted(glob.glob(pat, recursive=True)):
            if os.path.isfile(p) and not os.path.islink(p) and p not in seen:
                try:
                    sz = os.path.getsize(p)
                    if sz >= min_bytes:
                        seen.add(p)
                        files.append(p)
                except OSError:
                    pass
    files.sort()
    return files

def is_textish(b: bytes) -> bool:
    if not b or b"\x00" in b[:4096]:
        return False
    sample = b[:4096]
    printable = sum(1 for c in sample if c in (9, 10, 13) or 32 <= c <= 126)
    return printable / len(sample) >= 0.85

def build_lm_dataset(out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    domain_specs = [
        ("python", ["/usr/lib/python3.12/**/*.py"]),
        ("rattle", ["/opt/sg-private/rattle-process/rattle/**/*.rt"]),
        ("c_headers", ["/usr/include/**/*.h"]),
        ("english_docs", ["/usr/share/doc/**/*.txt", "/usr/share/doc/**/README", "/usr/share/doc/**/NEWS", "/usr/share/doc/**/copyright"]),
    ]

    train_chunks = []
    index_lines = []
    eval_windows = []
    eval_groups = []
    manifest = {"domains": {}}
    cursor = 0
    rng = random.Random(20261224)

    for g_idx, (dname, pats) in enumerate(domain_specs):
        all_files = []
        for f in collect_files(pats, min_bytes=2048):
            try:
                raw = Path(f).read_bytes()
            except OSError:
                continue
            if is_textish(raw):
                all_files.append((f, raw))
        assert len(all_files) >= 10, f"Domain {dname} has too few text files: {len(all_files)}"
        split = int(len(all_files) * 0.8)
        tr_files = all_files[:split]
        ev_files = all_files[split:]

        # Concatenate train bytes up to 2,097,152 bytes per domain (8 MB total across 4 domains)
        tr_buf = bytearray()
        tr_used = 0
        for f, raw in tr_files:
            tr_buf.extend(raw)
            tr_buf.append(10)
            tr_used += 1
            if len(tr_buf) >= 2_097_152:
                break
        tr_bytes = bytes(tr_buf[:2_097_152])
        assert len(tr_bytes) >= 100_000, f"Train domain {dname} too small: {len(tr_bytes)}"

        # Concatenate strictly disjoint held-out eval files and extract 64 non-overlapping 257-byte windows
        ev_buf = bytearray()
        for f, raw in ev_files:
            ev_buf.extend(raw)
            ev_buf.append(10)
            if len(ev_buf) >= 512_000:
                break
        ev_bytes = bytes(ev_buf)
        assert len(ev_bytes) >= 64 * WIN, f"Eval domain {dname} too small: {len(ev_bytes)}"
        stride = max(WIN, (len(ev_bytes) - WIN) // 64)
        for k in range(64):
            off = k * stride
            eval_windows.append(ev_bytes[off:off + WIN])
            eval_groups.append(g_idx)

        train_chunks.append(tr_bytes)
        index_lines.append(f"{dname} {cursor} {len(tr_bytes)}\n")
        manifest["domains"][dname] = {
            "group_id": g_idx,
            "train_files": tr_used,
            "eval_files": len(ev_files),
            "train_bytes": len(tr_bytes),
            "eval_windows": 64,
            "train_sha256": hashlib.sha256(tr_bytes).hexdigest(),
        }
        cursor += len(tr_bytes)

    # Build paired prefix-corrupted counterfactual eval windows:
    # Replace first 128 prefix bytes with a window from another domain, keep bytes [128..256] identical
    corrupt_windows = []
    N_ev = len(eval_windows)
    for i in range(N_ev):
        donor = eval_windows[(i + 64) % N_ev]
        orig = eval_windows[i]
        corrupt_windows.append(donor[:128] + orig[128:])

    (out_dir / "lm_train.bin").write_bytes(b"".join(train_chunks))
    (out_dir / "lm_train.idx").write_text("".join(index_lines))
    (out_dir / "lm_eval.bin").write_bytes(b"".join(eval_windows))
    (out_dir / "lm_eval_grp.bin").write_bytes(bytes(eval_groups))
    (out_dir / "lm_eval_corrupt.bin").write_bytes(b"".join(corrupt_windows))
    # Tiny 2-window sample for parity verification
    (out_dir / "parity_sample.bin").write_bytes(eval_windows[0] + eval_windows[64])

    manifest["eval_windows_total"] = N_ev
    manifest["eval_tail_scored"] = 128
    manifest["lm_train_sha256"] = hashlib.sha256((out_dir / "lm_train.bin").read_bytes()).hexdigest()
    manifest["lm_eval_sha256"] = hashlib.sha256((out_dir / "lm_eval.bin").read_bytes()).hexdigest()
    return manifest

def build_recall_dataset(out_dir: Path):
    # Distances: 16 (on-tap), 45 (off-tap), 128 (max single-layer tap), 175 (beyond 128 off-tap), 224 (near-edge multi-layer)
    distances = [16, 45, 128, 175, 224]
    keys_alpha = "abcdefghijklmnopqrstuvwxyz"
    vals_alpha = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    filler_alpha = " .,-+/:_~"

    def make_seq(rng: random.Random, dist: int):
        buf = [ord(rng.choice(filler_alpha)) for _ in range(WIN)]
        # Query "?k1k2=" at 250..253, target value V1V2V3 at 254..256
        k1, k2 = rng.choice(keys_alpha), rng.choice(keys_alpha)
        v = [rng.choice(vals_alpha) for _ in range(3)]
        target_key = k1 + k2
        eq_pos = 253 - dist
        # Plant ";k1k2=V1V2V3;" covering [eq_pos-3 .. eq_pos+4]
        binding = f";{k1}{k2}={v[0]}{v[1]}{v[2]};"
        start = eq_pos - 3
        assert 0 <= start and start + len(binding) <= 249, f"bad start {start}"
        for idx, ch in enumerate(binding):
            buf[start + idx] = ord(ch)

        occupied = [(start - 1, start + len(binding) + 1)]
        used_keys = {target_key}
        # Plant 7 distractor key-value bindings at random non-overlapping positions
        for _ in range(7):
            for _try in range(40):
                p = rng.randrange(1, 240)
                if any(not (p + 9 < a or p > b) for a, b in occupied):
                    continue
                dk = rng.choice(keys_alpha) + rng.choice(keys_alpha)
                if dk in used_keys:
                    continue
                used_keys.add(dk)
                dv = "".join(rng.choice(vals_alpha) for _ in range(3))
                db = f";{dk}={dv};"
                for idx, ch in enumerate(db):
                    buf[p + idx] = ord(ch)
                occupied.append((p - 1, p + len(db) + 1))
                break

        q = f"?{k1}{k2}={v[0]}{v[1]}{v[2]}"
        assert len(q) == 7
        for idx, ch in enumerate(q):
            buf[250 + idx] = ord(ch)

        mask = [0.0] * T
        mask[253] = 1.0
        mask[254] = 1.0
        mask[255] = 1.0
        return bytes(buf), mask

    rng_tr = random.Random(900101)
    tr_x, tr_m = bytearray(), bytearray()
    n_tr_per = 3200
    for d in distances:
        for _ in range(n_tr_per):
            seq, msk = make_seq(rng_tr, d)
            tr_x.extend(seq)
            tr_m.extend(struct.pack(f"<{T}f", *msk))

    rng_ev = random.Random(900202)
    ev_x, ev_m, ev_g = bytearray(), bytearray(), bytearray()
    n_ev_per = 200
    for g_idx, d in enumerate(distances):
        for _ in range(n_ev_per):
            seq, msk = make_seq(rng_ev, d)
            ev_x.extend(seq)
            ev_m.extend(struct.pack(f"<{T}f", *msk))
            ev_g.append(g_idx)

    (out_dir / "recall_train_x.bin").write_bytes(bytes(tr_x))
    (out_dir / "recall_train_m.bin").write_bytes(bytes(tr_m))
    (out_dir / "recall_eval_x.bin").write_bytes(bytes(ev_x))
    (out_dir / "recall_eval_m.bin").write_bytes(bytes(ev_m))
    (out_dir / "recall_eval_g.bin").write_bytes(bytes(ev_g))

    return {
        "distances": distances,
        "train_sequences": len(distances) * n_tr_per,
        "eval_sequences": len(distances) * n_ev_per,
        "chance_byte_acc_36": 1.0 / 36.0,
        "eval_x_sha256": hashlib.sha256(bytes(ev_x)).hexdigest(),
    }

if __name__ == "__main__":
    out = Path("/mnt/geth-vol1/agy-dyadic-scaled-20261224/rattle/rattle/experiments/gpu-ptx-backend/integration/scaled562k/data")
    m = {"lm": build_lm_dataset(out), "recall": build_recall_dataset(out)}
    (out / "DATA_MANIFEST.json").write_text(json.dumps(m, indent=2))
    print(json.dumps(m, indent=2))
