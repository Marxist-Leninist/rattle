#!/usr/bin/env python3
"""Reconstruct the byte split from a local git checkout, independent of PyTorch."""
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys


def verify(repo, receipt):
    data = receipt['data']
    docs = {}
    for key, digest in data['sha256'].items():
        raw = subprocess.check_output(['git', '-C', str(repo), 'show',
            data['revision'] + ':' + data['path'] + key + '.md'])
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError('Document digest mismatch')
        docs[key] = raw
    held = docs.pop(data['held_out'])
    size = receipt['seq_len'] + 1
    pieces = lambda raw: [raw[i*size:(i+1)*size] for i in range(len(raw)//size)]
    test = list(dict.fromkeys(pieces(held)))
    random.Random(990176).shuffle(test)
    test = test[:data['test_chunks']]
    if hashlib.sha256(b''.join(test)).hexdigest() != receipt['test_sha256']:
        raise ValueError('Held-out bytes changed')
    raw = [row for doc in docs.values() for row in pieces(doc)]
    bad = {row for row in raw if any(row[i:i+32] in held for i in range(size-31))}
    train = list(dict.fromkeys(r for r in raw if r not in bad))
    removed = sum(r in bad for r in raw)
    if (set(train).intersection(test) or len(train) != data['deduplicated_training_chunks']
            or len(raw) != data['raw_training_chunks'] or removed != data['rejected_for_32byte_overlap']):
        raise ValueError('Train/test split mismatch')
    order = {}
    for run in receipt['runs']:
        pool = train.copy()
        random.Random(run['seed']+775).shuffle(pool)
        n = receipt['fixed_steps'] * receipt['batch']
        if len(pool) < n:
            raise ValueError('Not enough unique examples')
        order[run['seed']] = hashlib.sha256(b''.join(pool[:n])).hexdigest()
    print(json.dumps(dict(test_chunks=len(test), training_pool=len(train), removed_32byte_matches=removed,
                          ordered_fixed_token_train_sha256=order), indent=2))


if __name__ == '__main__':
    receipt = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).with_name('longer.json')
    verify(Path(sys.argv[1]), json.loads(receipt.read_text()))
