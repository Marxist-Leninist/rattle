#!/usr/bin/env python3
"""Create an isolated, pinned proof overlay; never rewrite the core source."""
import argparse
import hashlib
import json
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base-package', type=Path, required=True)
    p.add_argument('--draft', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    base = args.base_package.resolve(strict=True)
    out = args.out.resolve()
    if out.exists():
        raise RuntimeError('A fresh overlay directory is required')
    original = json.loads((base/'proof-map.json').read_text())
    if original['selected_function'] != 'slice-disjoint-unproved-greatest_divisor':
        raise RuntimeError('Unexpected reviewed base proof map')
    if len(original['entries']) != 29 or len(original['required_exports']) != 37:
        raise RuntimeError('Incomplete mandatory-law dependency map')
    out.mkdir(parents=True)
    entries = []
    for item in original['entries']:
        item = dict(item)
        if item['origin'] == 'package':
            source = base/item['relative_path']
            if sha(source) != item['sha256']:
                raise RuntimeError('Base proof entry changed: '+item['name'])
            target = out/item['relative_path']
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(source.read_bytes())
        entries.append(item)
    root = out/'entries/Lib.antt'
    root.write_text(root.read_text() + '\npub mod HiddenAddress\n'
                    'pub from Rattle.core.crate.proofs.HiddenAddress {𝓁} use\n'
                    '    object-unproved-address_of_hidden-by_hand, ptr-impl-NonNull-T-as_ptr-by_hand\n')
    next(item for item in entries if item['name'] == 'Lib.antt')['sha256'] = sha(root)
    target = out/'entries/HiddenAddress.antt'
    target.write_bytes(args.draft.read_bytes())
    entries.append({'name': 'HiddenAddress.antt', 'origin': 'package',
                    'relative_path': 'entries/HiddenAddress.antt', 'sha256': sha(target)})
    result = {**original, 'selected_function': 'object-unproved-address_of_hidden',
              'base_proof_map_sha256': sha(base/'proof-map.json'),
              'required_exports': sorted(set(original['required_exports']) | {
                  'object-unproved-address_of_hidden-by_hand', 'ptr-impl-NonNull-T-as_ptr-by_hand'}),
              'entries': sorted(entries, key=lambda x:x['name'])}
    (out/'proof-map.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({'proof_map': str(out/'proof-map.json'), 'files': len(entries)}))


if __name__ == '__main__':
    main()
