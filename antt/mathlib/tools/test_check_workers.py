#!/usr/bin/env python3
"""Exercise check.py's real pool helpers with mismatched worker argv."""
import concurrent.futures
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import tempfile

os.environ["JOBS"] = "2"
import check


def semantic_index(result):
    path, module, rows, imports = result
    return path, module, [(names, lean, size, sorted(uses.splitlines()))
                           for names, lean, size, uses in rows], imports


def exercise(method):
    lib, base = check.LIB, check.BASE
    assert (lib, base) == (("proof", "mathlib") if check.OVER else ("ml", "ml"))
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        draft = root / "draft.jsonl"
        decl = dict(name="held-type-foo", kind="text", sig="pub def example",
                    lean="Example", uses=[["foo", f"{base}.Base.Example"],
                    ["local", f"{lib}.Test.Mod"], ["dependency", f"{lib}.Other"]],
                    term_uses=[["prim", "Prim"]])
        draft.write_text(json.dumps({"module": "Test.Mod"}) + "\n"
                         + json.dumps(decl) + "\n", encoding="utf-8")
        names = root / "names.antt"
        names.write_text(f"{base}.Example.Foo\nmod Child\n", encoding="utf-8")
        serial = root / "serial.antt"
        target = root / "parallel.antt"
        direct_index = check.index(draft)
        direct_lines = check.write((draft, serial, ["Child"], [0]))
        direct_named = check.named(names)
        assert direct_index[2][0][2] > 0
        assert direct_index[3] == {"Other"}
        assert f"from {lib}.Test.Mod use" not in serial.read_text()
        assert f"from {lib}.Other use dependency" in serial.read_text()
        assert direct_named == ({"Example.Foo"}, ["Child"])
        # A future worker may import check.py with different argv. Force that
        # scenario rather than relying on a platform's default start method.
        sys.argv[:] = [sys.argv[0]] + ([] if check.OVER else ["--over"])
        ctx = mp.get_context(method)
        factory = getattr(check, "worker_pool", None)
        pool = factory(ctx) if factory else concurrent.futures.ProcessPoolExecutor(2, mp_context=ctx)
        with pool:
            indexed = pool.submit(check.index, draft).result(timeout=30)
            lines = pool.submit(check.write, (draft, target, ["Child"], [0])).result(timeout=30)
            named = pool.submit(check.named, names).result(timeout=30)
        failures = []
        if semantic_index(indexed) != semantic_index(direct_index):
            failures.append("index")
        if lines != direct_lines or target.read_bytes() != serial.read_bytes():
            failures.append("write")
        if named != direct_named:
            failures.append("named")
        print(f"{method} {lib}/{base}: " + (",".join(failures) if failures else "PASS"))
        return bool(failures)


if __name__ == "__main__":
    mode_args = sys.argv[1:]
    method = mode_args[-1]
    assert method in mp.get_all_start_methods()
    sys.exit(exercise(method))
