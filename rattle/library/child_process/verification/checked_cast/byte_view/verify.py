#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run the standalone SMT-LIB view model, optionally checking source identities."""
import argparse
import ctypes
import hashlib
import json
from pathlib import Path
import re
import resource
import sys

HERE = Path(__file__).resolve().parent
def sha(data):
    return hashlib.sha256(data).hexdigest()

def z3(data):
    lib = ctypes.CDLL("libz3.so.4")
    ptr, text = ctypes.c_void_p, ctypes.c_char_p
    for name, result, params in [
        ("Z3_get_full_version", text, []),
        ("Z3_mk_config", ptr, []),
        ("Z3_mk_context", ptr, [ptr]),
        ("Z3_del_config", None, [ptr]),
        ("Z3_eval_smtlib2_string", text, [ptr, text]),
        ("Z3_del_context", None, [ptr]),
    ]:
        fn = getattr(lib, name)
        fn.argtypes = params
        fn.restype = result
    config = lib.Z3_mk_config()
    context = lib.Z3_mk_context(config)
    try:
        output = lib.Z3_eval_smtlib2_string(context, data).decode()
        return lib.Z3_get_full_version().decode(), output.split()
    finally:
        lib.Z3_del_context(context)
        lib.Z3_del_config(config)

inputs = [
    'library/core/src/slice/disjoint/alignment.rt',
    'library/core/src/slice/disjoint/unproved.rt',
    'library/core/src/ptr/addresses.rt',
    'library/core/proofs/Alignment.antt',
    'library/core/specs/Sequences/Slice.antt',
    'logic/semantics/language/src/Target.antt',
    'logic/semantics/language/src/Value.antt',
    'logic/semantics/language/src/Layout/Scalars.antt',
    'logic/semantics/language/src/Bytes.antt',
]

def mutant_checks(data, tags):
    # Every variant runs the same solver queries. Require a concrete counterexample
    # to its designated law, independently of unrelated satisfiable examples.
    cases = [
        ('ignore initial alignment', '(mod (- p) 2)', '0', 1, 6),
        ('one extra word', '(div (- n s) 2)', '(+ 1 (div (- n s) 2))', 1, 3),
        ('overlapping stride', '(+ s (* 2 j))', '(+ s j)', 1, 4),
        ('swapped store', '(store (store a x (low v)) (+ x 1) (high v))',
                          '(store (store a x (high v)) (+ x 1) (low v))', 1, 9),
        ('restore a stale zero word', '(select middle (div (- x s) 2))', '0', 2, 12),
    ]
    rows=[]
    laws=[i for i,(kind,_) in enumerate(tags) if kind=='law']
    for description,old,new,number,law in cases:
        if data.count(old.encode())!=number:
            raise ValueError('Unexpected mutation site count for '+description)
        modified=data.replace(old.encode(), new.encode())
        _,out=z3(modified)
        if len(out)!=len(tags):
            raise ValueError('Incomplete mutation result')
        index=laws[law-1]
        rows.append(dict(mutation=description,model_sha256=sha(modified),
                         challenged_law=tags[index][1],counterexample=out[index]))
    return rows

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rattle', type=Path, help="Rattle source directory containing library/ and logic/")
    parser.add_argument('--check-receipt', type=Path,
                        help="Reject changes to recorded runner, model or supplied source inputs")
    args = parser.parse_args()
    data = (HERE/'byte-view.smt2').read_bytes()
    tags = re.findall(r'^; (witness|law|fault) (.+)$', data.decode(), re.M)
    if [k for k,_ in tags] != ['witness']*3 + ['law']*12 + ['fault']*5:
        raise ValueError('Unexpected checks or check order')
    if len(tags) != data.count(b'(check-sat)'):
        raise ValueError('Unexpected query count')
    version, answers = z3(data)
    if len(answers) != len(tags):
        raise ValueError(f'Unexpected solver response {answers}')
    rows = [dict(kind=k, description=label, expected='unsat' if k=='law' else 'sat', observed=ans)
            for (k,label),ans in zip(tags, answers)]
    passed = all(x['expected']==x['observed'] for x in rows)
    mutations = mutant_checks(data,tags)
    passed = passed and all(v['counterexample']=='sat' for v in mutations)
    record = dict(scope='Independent x86-64 u8 to u16 to u8 mathematical byte model. No Rattle ownership verdict.',
                  status='passed' if passed else 'failed', solver=version,
                  model_sha256=sha(data), runner_sha256=sha(Path(__file__).read_bytes()),
                  checks=rows, mutations=mutations, peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if args.rattle:
        record["source_sha256"] = {p:sha((args.rattle/p).read_bytes()) for p in inputs}
    if args.check_receipt:
        previous=json.loads(args.check_receipt.read_text())
        for field in ['status','model_sha256','runner_sha256','checks','mutations'] + (['source_sha256'] if args.rattle else []):
            if record[field] != previous.get(field):
                raise ValueError('Receipt mismatch: '+field)
    print(json.dumps(record,indent=2))
    return 0 if passed else 1

if __name__ == '__main__':
    sys.exit(main())
