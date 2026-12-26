# SPDX-License-Identifier: Apache-2.0
"""Translation validation for the pinned moments library. No native code from the image runs."""
import hashlib
import json
from pathlib import Path
import sys

from contracts import specs, query
from image import inspect
from model import execute, solve, word

IMAGE = "7d2a053781579d80979f07c676af298f187bb1a28e1444b1db4187dfcaf9ff76"
HERE = Path(__file__).resolve().parent

# One changed machine byte per body. Concrete witnesses make SAT controls reproducible.
# The original UNSAT queries do not constrain the inputs.
mutants = {
    "append_count": ("488d4f01", "488d4f02", [1]),
    "append_sum": ("4881fe01020000", "4881fe00020000", [1, 512]),
    "append_square_sum": ("4803fe", "482bfe", [7, 2]),
    "append_product_sum": ("480faff2", "480faff6", [0, 2, 3]),
    "merge_count": ("4803fe", "482bfe", [5, 2]),
    "merge_sum": ("4803fe", "482bfe", [5, 2]),
    "merge_square_sum": ("4803fe", "482bfe", [5, 2]),
    "scatter_nonnegative": ("0f93c0", "0f97c0", [2, 4, 8]),
    "scatter_numerator": ("480faffa", "480fafff", [2, 1, 3]),
    "population_denominator": ("4883f840", "4883f83f", [64]),
    "sample_denominator": ("488d47ff", "488d47fe", [4]),
    "covariance_magnitude": ("482bce", "4803ce", [3, 6, 6, 14]),
    "covariance_sign": ("b802000000", "b801000000", [3, 6, 9, 14]),
    "gram_psd_gate": ("0f93c0", "0f97c0", [6, 24, 12]),
}


def validate(rows):
    if set(rows) != set(specs) or set(mutants) != set(specs):
        raise RuntimeError("incomplete coverage")
    totals = {"bytes": 0, "instructions": 0, "return_paths": 0, "unsat": 0, "sat_mutants": 0}
    for name, (arity, _) in specs.items():
        row = rows[name]
        code = bytes.fromhex(row["bytes"])
        expr, count, paths = execute(code, arity)
        text = query(name, expr)
        answer, version = solve(text)
        if answer != "unsat":
            raise RuntimeError(f"{name} differs or is inconclusive: {answer}")
        before, after, witness = mutants[name]
        old, new = bytes.fromhex(before), bytes.fromhex(after)
        damaged = code.replace(old, new)
        changes = [i for i, (a, b) in enumerate(zip(code, damaged)) if a != b]
        if len(changes) != 1 or len(code) != len(damaged) or len(witness) != arity:
            raise RuntimeError(name)
        mutant, _, _ = execute(damaged, arity)
        fixed = "".join(f"(assert (= {var} {word(x)}))\n" for var, x in zip("abcd", witness))
        result, _ = solve(query(name, mutant).replace("(check-sat)", fixed + "(check-sat)"))
        if result != "sat":
            raise RuntimeError(f"{name} mutation undetected: {result}")
        i = changes[0]
        row.update(instructions=count, return_paths=paths, inequality=answer,
                   query_sha256=hashlib.sha256(text.encode()).hexdigest(),
                   mutation={"offset": i, "from": hex(code[i]), "to": hex(damaged[i]),
                             "witness": witness, "inequality": result})
        totals["bytes"] += len(code)
        totals["instructions"] += count
        totals["return_paths"] += paths
        totals["unsat"] += 1
        totals["sat_mutants"] += 1
    return totals, version


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: python3 -B check.py moments.so | --leaves-only")
    if sys.argv[1] == "--leaves-only":
        saved = json.loads((HERE / "receipt.json").read_text())
        rows = {k: {"bytes": v["bytes"]} for k, v in saved["leaves"].items()}
        totals, version = validate(rows)
        if totals != saved["totals"] or any(
                saved["leaves"][k][field] != value for k, v in rows.items() for field, value in v.items()):
            raise RuntimeError("embedded leaf replay differs")
        print("PASS embedded arithmetic only", totals, version)
        return
    path = Path(sys.argv[1]).resolve()
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != IMAGE:
        raise RuntimeError("unexpected linked image")
    rows = inspect(path, data)
    totals, version = validate(rows)
    # Exercise structural checks directly on altered in-memory ELF bytes. The
    # pinned image uses identity file offsets for both executable PT_LOADs.
    first = rows["append_count"]
    rejected = []
    for location, delta, reason in [("stub", 12, "adapter mismatch"),
                                    ("adapter", 6, "adapter bytes mismatch")]:
        damaged = bytearray(data)
        index = int(first[location], 16) + delta
        damaged[index] ^= 1
        try:
            inspect(path, damaged)
        except ValueError as e:
            if not str(e).startswith(reason):
                raise
            rejected.append({"file_offset": hex(index), "reason": reason})
        else:
            raise RuntimeError("mutated " + location + " accepted")
    report = {"image_sha256": IMAGE, "libz3": version, "totals": totals,
              "rejected_elf_mutations": rejected, "leaves": rows}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
