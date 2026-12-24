# SPDX-License-Identifier: Apache-2.0
import hashlib, json, random, struct
from pathlib import Path

T = 256
WIN = T + 1
DISTANCES = [16, 45, 128, 175, 224]
KEYS = list("abcdefghijklmnopqrstuvwxyz")
VALS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
FILLER = list(" .,-+/:_~")

def make_seq(rng: random.Random, force_dist=None):
    buf = [ord(rng.choice(FILLER)) for _ in range(WIN)]
    chosen_keys = rng.sample(KEYS, 16)
    chosen_vals = [rng.choice(VALS) for _ in range(16)]
    kv = list(zip(chosen_keys, chosen_vals))

    q_order = list(range(16))
    rng.shuffle(q_order)
    for j, qi in enumerate(q_order):
        k, v = kv[qi]
        qp = 204 + 3 * j
        buf[qp] = ord('?')
        buf[qp + 1] = ord(k)
        buf[qp + 2] = ord(v)

    occupied = []
    placed = {}
    target_t = None
    if force_dist is not None:
        valid_js = [j for j in range(16) if 0 <= (204 + 3 * j + 1 - force_dist) <= 198]
        j0 = rng.choice(valid_js)
        qi0 = q_order[j0]
        q_kpos = 204 + 3 * j0 + 1
        b_start = q_kpos - force_dist
        k0, v0 = kv[qi0]
        buf[b_start] = ord(k0)
        buf[b_start + 1] = ord(v0)
        occupied.append((b_start, b_start + 2))
        placed[qi0] = b_start
        target_t = q_kpos

    rem = [i for i in range(16) if i not in placed]
    rng.shuffle(rem)
    slots = [s * 3 for s in range(66) if all(s * 3 + 2 <= a or s * 3 >= b for a, b in occupied)]
    rng.shuffle(slots)
    assert len(slots) >= len(rem)
    for qi, b_start in zip(rem, slots):
        k, v = kv[qi]
        buf[b_start] = ord(k)
        buf[b_start + 1] = ord(v)
        placed[qi] = b_start

    mask = [0.0] * T
    if force_dist is None:
        for j in range(16):
            mask[204 + 3 * j + 1] = 1.0
    else:
        mask[target_t] = 1.0
    return bytes(buf), mask

out = Path("/mnt/geth-vol1/agy-dyadic-scaled-20261224/rattle/rattle/experiments/gpu-ptx-backend/integration/scaled562k/data")
rng_tr = random.Random(880101)
tr_x, tr_m = bytearray(), bytearray()
for _ in range(16000):
    seq, msk = make_seq(rng_tr, force_dist=None)
    tr_x.extend(seq)
    tr_m.extend(struct.pack(f"<{T}f", *msk))

rng_ev = random.Random(880202)
ev_x, ev_m, ev_g = bytearray(), bytearray(), bytearray()
for g_idx, d in enumerate(DISTANCES):
    for _ in range(200):
        seq, msk = make_seq(rng_ev, force_dist=d)
        ev_x.extend(seq)
        ev_m.extend(struct.pack(f"<{T}f", *msk))
        ev_g.append(g_idx)

(out / "mqar2_train_x.bin").write_bytes(bytes(tr_x))
(out / "mqar2_train_m.bin").write_bytes(bytes(tr_m))
(out / "mqar2_eval_x.bin").write_bytes(bytes(ev_x))
(out / "mqar2_eval_m.bin").write_bytes(bytes(ev_m))
(out / "mqar2_eval_g.bin").write_bytes(bytes(ev_g))

meta = {
    "task": "Zoology-style 16-query shuffled MQAR (kV bindings -> ?k predicts V; 26 keys, 36 values, chance=2.78%)",
    "distances": DISTANCES,
    "train_sequences": 16000,
    "eval_sequences": 1000,
    "eval_x_sha256": hashlib.sha256(bytes(ev_x)).hexdigest(),
}
(out / "MQAR2_MANIFEST.json").write_text(json.dumps(meta, indent=2))
print(json.dumps(meta, indent=2))
