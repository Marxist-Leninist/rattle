# SPDX-License-Identifier: Apache-2.0
import hashlib, json, random, struct
from pathlib import Path

T = 256
WIN = T + 1
DISTANCES = [16, 45, 128, 175, 224]
KEYS = list("abcdefghijklmnop")          # 16 keys
VALS = list("ABCDEFGHIJKLMNOP")          # 16 values (chance = 6.25%, 4.000 bpb)
BLANK = ord('.')
N_PAIRS = 8

def overlaps(a, b, occ):
    for x, y in occ:
        if not (b <= x or a >= y):
            return True
    return False

def make_seq(rng: random.Random, force_dist=None):
    # Each binding is 2 bytes: [b_k, b_v] at (bp, bp+1)
    # Each query is 3 bytes: ['?', k, v] at (qp, qp+1, qp+2)
    # Distance d = (qp + 1) - (bp + 1) = qp - bp
    # So at exact d=16 or d=128, b_v is literally 16 or 128 bytes behind q_k!
    for _attempt in range(200):
        buf = [BLANK] * WIN
        occ = []
        chosen_keys = rng.sample(KEYS, N_PAIRS)
        chosen_vals = [rng.choice(VALS) for _ in range(N_PAIRS)]
        kv = list(zip(chosen_keys, chosen_vals))
        mask = [0.0] * T
        ok = True
        target_t = None

        # Place pair 0 first (if force_dist is set, enforce exact d)
        pairs = list(range(N_PAIRS))
        for idx_i, pi in enumerate(pairs):
            k, v = kv[pi]
            placed = False
            for _try in range(80):
                if idx_i == 0 and force_dist is not None:
                    d = force_dist
                else:
                    # Uniform across [12, 232] so all eval distances {16,45,128,175,224} are well-covered
                    d = rng.randint(12, 232)
                # Need 0 <= bp and bp + 2 <= qp (so d >= 2) and qp + 2 < WIN (so qp <= 254)
                max_bp = 254 - d
                if max_bp < 0:
                    continue
                bp = rng.randint(0, max_bp)
                qp = bp + d
                # Keep 1-byte separation from other spans to avoid accidental adjacency
                if overlaps(bp - 1, bp + 3, occ) or overlaps(qp - 1, qp + 4, occ):
                    continue
                buf[bp] = ord(k)
                buf[bp + 1] = ord(v)
                buf[qp] = ord('?')
                buf[qp + 1] = ord(k)
                buf[qp + 2] = ord(v)
                occ.append((bp, bp + 2))
                occ.append((qp, qp + 3))
                if force_dist is None:
                    mask[qp + 1] = 1.0
                elif idx_i == 0:
                    mask[qp + 1] = 1.0
                    target_t = qp + 1
                placed = True
                break
            if not placed:
                ok = False
                break
        if ok:
            assert sum(mask) == (N_PAIRS if force_dist is None else 1.0)
            if force_dist is not None:
                # Verify exact distance d = q_kpos - b_vpos
                assert buf[target_t] == ord(kv[0][0])
                assert buf[target_t + 1] == ord(kv[0][1])
                assert buf[target_t - force_dist] == ord(kv[0][1])
                assert buf[target_t - force_dist - 1] == ord(kv[0][0])
            return bytes(buf), mask
    raise RuntimeError("failed to pack sequence")

out = Path("/mnt/geth-vol1/agy-dyadic-scaled-20261224/rattle/rattle/experiments/gpu-ptx-backend/integration/scaled562k/data")
rng_tr = random.Random(990101)
tr_x, tr_m = bytearray(), bytearray()
for _ in range(12000):
    seq, msk = make_seq(rng_tr, force_dist=None)
    tr_x.extend(seq)
    tr_m.extend(struct.pack(f"<{T}f", *msk))

rng_ev = random.Random(990202)
ev_x, ev_m, ev_g = bytearray(), bytearray(), bytearray()
for g_idx, d in enumerate(DISTANCES):
    for _ in range(200):
        seq, msk = make_seq(rng_ev, force_dist=d)
        ev_x.extend(seq)
        ev_m.extend(struct.pack(f"<{T}f", *msk))
        ev_g.append(g_idx)

(out / "mqar3_train_x.bin").write_bytes(bytes(tr_x))
(out / "mqar3_train_m.bin").write_bytes(bytes(tr_m))
(out / "mqar3_eval_x.bin").write_bytes(bytes(ev_x))
(out / "mqar3_eval_m.bin").write_bytes(bytes(ev_m))
(out / "mqar3_eval_g.bin").write_bytes(bytes(ev_g))

meta = {
    "task": "Clean Zoology 8-pair MQAR (blank '.' filler, 16 keys, 16 values, chance=6.25%, 4.000 bpb; d = q_kpos - b_vpos; uniform train distances [12..232])",
    "distances": DISTANCES,
    "train_sequences": 12000,
    "eval_sequences": 1000,
    "eval_x_sha256": hashlib.sha256(bytes(ev_x)).hexdigest(),
    "train_x_sha256": hashlib.sha256(bytes(tr_x)).hexdigest(),
}
(out / "MQAR3_MANIFEST.json").write_text(json.dumps(meta, indent=2))
print(json.dumps(meta, indent=2))
