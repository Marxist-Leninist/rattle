#!/usr/bin/env python3
"""Locate inputs explicitly and replay the unchanged, pinned evidence auditor.

No compiler or proof command is executed. Remaining arguments are forwarded to
the auditor, which independently validates archive, recipe and output bindings.
"""
import argparse
import hashlib
import importlib.util
from pathlib import Path
import sys

sys.dont_write_bytecode = True
if sys.flags.optimize:
    raise RuntimeError('Optimized Python is not permitted')

def main():
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument('--recipe', type=Path, required=True)
    parser.add_argument('--producer', type=Path, required=True)
    parser.add_argument('--auditor', type=Path,
                        default=Path(__file__).resolve().parent / 'records/analyze.py')
    paths, remaining = parser.parse_known_args()
    auditor = paths.auditor.resolve(strict=True)
    expected = '3af31b22f8e8dcf7bbb40c1c90dc05016cad91eff66b602a0d085683ce1fba79'
    if hashlib.sha256(auditor.read_bytes()).hexdigest() != expected:
        raise RuntimeError('Evidence auditor differs from the reviewed source')
    recipe = paths.recipe.resolve(strict=True)
    producer = paths.producer.resolve(strict=True)
    if not recipe.is_dir() or not producer.is_file():
        raise RuntimeError('Recipe must be a directory and producer must be a file')
    spec = importlib.util.spec_from_file_location('pinned_matched_result_auditor', auditor)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.PACKAGE = recipe
    module.PRODUCER = producer
    sys.argv = [str(auditor), *remaining]
    module.main()

if __name__ == '__main__':
    main()
