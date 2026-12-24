# SPDX-License-Identifier: Apache-2.0
import hashlib, json, random, struct, zipfile
from pathlib import Path

T = 256
WIN = T + 1
DISTANCES = [16, 45, 128, 175, 224]
KEYS = list("abcdefghijklmnopqrstuvwxyz")          # 26 single-byte keys
VALS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789") # 36 single-byte values
FILLER = list(" .,-+/:_~")

def make_mqar_seq(rng: random.Random, force_dist=None):
    # Layout: 16 bindings "k=V;" scattered across [0..187], 16 shuffled queries "?k=V" in [192..255]
    buf = [ord(rng.choice(FILLER)) for _ in range(WIN)]
    chosen_keys = rng.sample(KEYS, 16)
    chosen_vals = [rng.choice(VALS) for _ in range(16)]
    kv = list(zip(chosen_keys, chosen_vals))

    # Shuffle query order in [192..255] (query j at 192+4j: '?' k '=' V)
    q_order = list(range(16))
    rng.shuffle(q_order)
    for j, qi in enumerate(q_order):
        k, v = kv[qi]
        qpos = 192 + 4 * j
        buf[qpos] = ord('?')
        buf[qpos + 1] = ord(k)
        buf[qpos + 2] = ord('=')
        buf[qpos + 3] = ord(v)

    occupied = []
    placed = {}
    target_q_t = None

    if force_dist is not None:
        # Pick a query slot j whose '=' at 192+4j+2 allows binding '=' at eq_q - force_dist >= 1 and <= 185
        valid_js = [j for j in range(16) if 1 <= (192 + 4 * j + 2 - force_dist) <= 185]
        j0 = rng.choice(valid_js)
        qi0 = q_order[j0]
        eq_q = 192 + 4 * j0 + 2
        b_start = eq_q - force_dist - 1
        k0, v0 = kv[qi0]
        for off, ch in enumerate(f"{k0}={v0};"):
            buf[b_start + off] = ord(ch)
        occupied.append((b_start, b_start + 4))
        placed[qi0] = b_start
        target_q_t = eq_q  # input x[eq_q] == '=', target x[eq_q+1] == v0

    # Place remaining bindings randomly across [0..187] without overlap
    rem = [i for i in range(16) if i not in placed]
    rng.shuffle(rem)
    # 47 non-overlapping 4-byte slots in [0..187] (stride 4) minus any conflicting with forced binding
    slots = [s * 4 for s in range(47) if all(s * 4 + 4 <= a or s * 4 >= b for a, b in occupied)]
    rng.shuffle(slots)
    assert len(slots) >= len(rem)
    for qi, b_start in zip(rem, slots):
        k, v = kv[qi]
        for off, ch in enumerate(f"{k}={v};"):
            buf[b_start + off] = ord(ch)
        placed[qi] = b_start

    mask = [0.0] * T
    if force_dist is None:
        # Training: supervise ALL 16 query answers per sequence!
        for j in range(16):
            mask[192 + 4 * j + 2] = 1.0
    else:
        # Eval: score the exact query at distance force_dist!
        mask[target_q_t] = 1.0
    return bytes(buf), mask

out = Path("/mnt/geth-vol1/agy-dyadic-scaled-20261224/rattle/rattle/experiments/gpu-ptx-backend/integration/scaled562k/data")
rng_tr = random.Random(770101)
tr_x, tr_m = bytearray(), bytearray()
for _ in range(16000):
    seq, msk = make_mqar_seq(rng_tr, force_dist=None)
    tr_x.extend(seq)
    tr_m.extend(struct.pack(f"<{T}f", *msk))

rng_ev = random.Random(770202)
ev_x, ev_m, ev_g = bytearray(), bytearray(), bytearray()
for g_idx, d in enumerate(DISTANCES):
    for _ in range(200):
        seq, msk = make_mqar_seq(rng_ev, force_dist=d)
        ev_x.extend(seq)
        ev_m.extend(struct.pack(f"<{T}f", *msk))
        ev_g.append(g_idx)

(out / "mqar_train_x.bin").write_bytes(bytes(tr_x))
(out / "mqar_train_m.bin").write_bytes(bytes(tr_m))
(out / "mqar_eval_x.bin").write_bytes(bytes(ev_x))
(out / "mqar_eval_m.bin").write_bytes(bytes(ev_m))
(out / "mqar_eval_g.bin").write_bytes(bytes(ev_g))

meta = {
    "task": "16-query shuffled MQAR (26 keys -> 36 values, chance=2.78%, 5.170 bpb)",
    "distances": DISTANCES,
    "train_sequences": 16000,
    "train_queries_per_seq": 16,
    "eval_sequences": 1000,
    "eval_per_distance": 200,
    "eval_x_sha256": hashlib.sha256(bytes(ev_x)).hexdigest(),
}
(out / "MQAR_MANIFEST.json").write_text(json.dumps(meta, indent=2))
with zipfile.ZipFile("/tmp/mqar-data.zip", "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
    for fn in ["mqar_train_x.bin", "mqar_train_m.bin", "mqar_eval_x.bin", "mqar_eval_m.bin", "mqar_eval_g.bin", "MQAR_MANIFEST.json"]:
        zf.write(out / fn, "data/" + fn)
print("MQAR ZIP bytes:", Path("/tmp/mqar-data.zip").stat().st_size)
print(json.dumps(meta, indent=2))
