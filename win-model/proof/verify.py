# Copyright 2026 Open Rattle contributors
# SPDX-License-Identifier: Apache-2.0
"""Check named machine-code contracts in a Windows x86-64 PE image, without running it."""

from __future__ import annotations

import argparse
from importlib.metadata import version
from contextlib import nullcontext
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    sys.path.insert(0, str(HERE))

try:
    import z3
    import iced_x86  # noqa: F401 — diagnose a missing dependency before loading the checker
    import pefile
except ImportError as exc:
    raise SystemExit(
        f"Missing {exc.name}. Install win-model/proof/requirements.txt with this Python."
    ) from exc

from abi import prove_calls
from bounded import reciprocal
from captions import ORIGINAL, original_proofs
from entries import RELEASE, manifest
from machine import Image, Refused, require, sha
from scalar import Parser, prove_scalar
from witness import REPO, run_antt, decode_project, loader_project, write

WORKER = HERE / "examples/caption/src/main.rt"
SOURCE = "2369e3e2d92ac7909cb10fa46160d8241ca63e41ddd20206bcff48d0f1957e69"
TARGET = "x86_64-windows"
FORMAT = "windows-function-proof-v1"


def strict(fields):
    result = {}
    for k, v in fields:
        require(k not in result, "duplicate key " + k)
        result[k] = v
    return result


def inventory(root, patterns):
    items = {}
    for pat in patterns:
        for p in sorted(root.glob(pat)):
            if p.is_file():
                items[p.relative_to(root).as_posix()] = sha(p.read_bytes())
    require(bool(items), "missing proof input files")
    return sha(json.dumps(items, sort_keys=True).encode())


def input_map(image, source, layout):
    if source is None and layout is None:
        if image.sha256 == ORIGINAL:
            return "inlined-captions", None, None, None
        require(image.sha256 == RELEASE, "unknown build: supply a reviewed --source and --layout")
        raw = WORKER.read_bytes()
        require(sha(raw) == SOURCE, "changed reference source")
        # The cut is pinned by the complete source digest. Unknown packages
        # must provide a file containing only the contracted functions.
        defs = Parser(raw.decode("utf-8").split("#[unconfined]", 1)[0]).parse()
        rows = [
            dict(name=f.name, entry=f.entry, end=f.end, tail=list(f.other), frame=f.stack)
            for f in manifest()
        ]
        return "caption-worker", defs, rows, {"source": SOURCE, "imports": True}
    require(source is not None and layout is not None, "--source and --layout belong together")
    raw = source.read_bytes()
    body = layout.read_bytes()
    doc = json.loads(body, object_pairs_hook=strict)
    require(
        isinstance(doc, dict)
        and set(doc) == {"target", "image_sha256", "source_sha256", "file_io", "functions"},
        "layout fields",
    )
    require(
        doc["target"] == TARGET and doc["image_sha256"] == image.sha256, "layout image or target mismatch"
    )
    require(doc["source_sha256"] == sha(raw), "layout source mismatch")
    require(type(doc["file_io"]) is bool, "file_io must be boolean")
    defs = Parser(raw.decode("utf-8")).parse()
    rows = doc["functions"]
    require(
        isinstance(rows, list) and len(rows) == len(defs) and {r["name"] for r in rows} == set(defs),
        "each source function needs exactly one map entry",
    )
    require(len({r["entry"] for r in rows}) == len(rows), "aliased function entries")
    return (
        "scalar-functions",
        defs,
        rows,
        {"source": sha(raw), "layout": sha(body), "imports": doc["file_io"]},
    )


def model_bytes(source, root):
    """Read a real AnTT file or its checked-in third-party link.

    Git on Windows may materialise a link as a one-line regular file. Permit
    only the repository's mirrored module path, never an arbitrary pointer.
    The receipt identifies the actual module bytes used by AnTT.
    """
    here = source.relative_to(root)
    if source.is_symlink():
        raw = source.readlink().as_posix().encode("utf-8")
    else:
        raw = source.read_bytes()
        if not raw.startswith(b"../"):
            return raw
    require(here.suffix == ".antt" and here.parts[0] in ("antt", "x86-model"), "unexpected model link")
    family = here.parts[0]
    mirrored = Path(*here.parts[1:])
    groups = {"antt": ("batteries", "cubical", "lean4", "mathlib", "redtt"), "x86-model": ("lean4", "xed")}
    for group in groups[family]:
        expected = "../" * (len(here.parts) - 2) + "third_party/" + group + "/" + mirrored.as_posix()
        if raw != expected.encode("utf-8"):
            continue
        target = root / family / "third_party" / group / mirrored
        require(
            target.resolve().is_relative_to(root.resolve()) and not target.is_symlink(),
            "model source escaped the checkout",
        )
        require(target.is_file(), "missing third-party proof source: " + str(target.relative_to(root)))
        data = target.read_bytes()
        require(not data.startswith(b"../"), "nested text link")
        return data
    raise Refused("nonmatching model link: " + here.as_posix())


def prepare_models(path):
    # Only private copies are needed, even on Windows without symlink privileges.
    # Remap the two X86 library paths to the repository's actual AnTT library.
    folders = [
        "antt/lib",
        "win-model/win-call/antt",
        "win-model/win-user/antt",
        "win-model/win-load/antt",
        "x86-model/x86/antt",
    ]
    for folder in folders:
        src = REPO / folder
        require((src / "antt-project.json").is_file(), "missing model checkout: " + folder)
        for p in src.rglob("*"):
            if p.name != "antt-project.json" and p.suffix != ".antt":
                continue
            dest = path / p.relative_to(REPO)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(model_bytes(p, REPO))
    config = path / "x86-model/x86/antt/antt-project.json"
    cfg = json.loads(config.read_bytes(), object_pairs_hook=strict)
    require(cfg["mounts"] == {"std": "../../antt.lib", "native": "../../antt.lib/native"}, "new x86 mounts")
    cfg["mounts"] = {"std": "../../../antt/lib", "native": "../../../antt/lib/native"}
    write(config, json.dumps(cfg, sort_keys=True) + "\n")
    return inventory(path, ["**/*.antt", "**/antt-project.json"])


def model_checks(image, folder, imports, antt):
    models = folder / "models"
    fingerprint = prepare_models(models)
    decode = decode_project(image, folder / "decoder", models)
    loader = loader_project(image, folder / "loader", models)
    req = {"loader": folder / "loader/src", "decoder": folder / "decoder/src"}
    if imports:
        req["arguments"] = models / "win-model/win-call/antt/WinCall"
    before = sha(Path(antt).read_bytes())
    checks = {}
    for name, tree in req.items():
        checks[name] = run_antt(antt, tree, folder / (name + ".log"))
    require(
        fingerprint == inventory(models, ["**/*.antt", "**/antt-project.json"]),
        "models changed during check",
    )
    require(before == sha(Path(antt).read_bytes()), "AnTT changed during check")
    return dict(
        loader=loader,
        decoder=decode,
        modules=checks,
        inputs_sha256=fingerprint,
        antt_sha256=sha(Path(antt).read_bytes()),
    )


def verify(file, output, antt, source=None, layout=None):
    image = Image.read(file)
    classify, defs, rows, identity = input_map(image, source, layout)
    stamp = inventory(REPO, ["win-model/proof/*.py", "win-model/win-load/trace/check_image.py"])
    if identity is not None:
        before = (identity["source"], identity.get("layout"))
    checks = output / "queries"
    checks.mkdir()
    if defs is not None:
        values = [prove_scalar(image, defs, row, checks) for row in rows]
    else:
        values = original_proofs(image, checks)
    calls = prove_calls(image, checks) if not identity or identity["imports"] else []
    reciprocal(0xCCCCCCCCCCCCCCCD, 3, (1 << 64) - 1, checks / "divide_high_shift.smt2")
    reciprocal(0x199999999999999A, 0, 100000, checks / "divide_high.smt2")
    formal = model_checks(image, output, bool(calls), antt)
    require(sha(file.read_bytes()) == image.sha256, "executable changed during proof")
    if identity is not None:
        require(
            (sha((source or WORKER).read_bytes()), sha(layout.read_bytes()) if layout else None) == before,
            "source or layout changed during proof",
        )
    require(
        stamp == inventory(REPO, ["win-model/proof/*.py", "win-model/win-load/trace/check_image.py"]),
        "checker changed during proof",
    )
    result = {
        "format": FORMAT,
        "target": TARGET,
        "whole_program": False,
        "scope": classify,
        "result": "named contracts checked",
        "image_sha256": image.sha256,
        "source_inputs": identity,
        "checker_sha256": stamp,
        "solver": z3.get_version_string(),
        "decoder_version": version("iced-x86"),
        "pe_reader_version": version("pefile"),
        "queries_sha256": inventory(checks, ["*.smt2"]),
        "machine_contracts": values,
        "abi": calls,
        "antt": formal,
        "assumptions": [
            "The named entry points and input assignments match the intended functions and callers.",
            "The checked code and import table have the stated mapping and are left intact.",
            "The processor supports x86-64, CMOV and BMI2 and respects the modelled instruction semantics.",
            "Private stack, return address and all referenced buffers are valid, committed, separate and unmodified by other threads.",
            "Windows resolves imports as specified. WinCall normal-return, nonvolatile register and stack guarantees hold.",
            "The restricted parser, the PE reader, the x86 decoder and lifter, Z3, AnTT with native nat and the included models are trusted.",
        ],
        "excluded": [
            "Whole-process safety, termination, input parsing, runtime, OS implementation and any instructions outside the listed proofs.",
            "Speech recognition, translation quality and the user interface.",
        ],
    }
    write(output / "receipt.json", json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    ap.add_argument("image", type=Path)
    ap.add_argument("--source", type=Path, help="only the pure, contracted functions")
    ap.add_argument("--layout", type=Path, help="reviewed JSON entry map for that exact source and image")
    ap.add_argument("--antt", default="antt", help="AnTT executable")
    ap.add_argument("--out", type=Path, help="new evidence directory, including replayable queries")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    try:
        binary = shutil.which(a.antt)
        require(binary is not None, "install AnTT or supply --antt PATH")
        if a.out:
            a.out.mkdir(parents=True, mode=0o700, exist_ok=False)
        ctx = nullcontext(a.out) if a.out else tempfile.TemporaryDirectory(prefix="windows-proof-")
        with ctx as dst:
            result = verify(a.image, Path(dst).resolve(), Path(binary).resolve(), a.source, a.layout)
        if a.json:
            print(json.dumps(result, sort_keys=True))
        else:
            print(
                f"Windows x86-64: checked {len(result['machine_contracts'])} named machine-code contracts "
                f"and {len(result['abi'])} import adapter cases."
            )
            print("Image SHA-256", result["image_sha256"])
            print(
                "Scope:",
                result["scope"]
                + ". No whole-program verdict. The operating system and caller assumptions apply.",
            )
            if a.out:
                print("Evidence:", a.out / "receipt.json")
        return 0
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        RecursionError,
        UnicodeError,
        subprocess.SubprocessError,
        pefile.PEFormatError,
        z3.Z3Exception,
    ) as exc:
        print("Windows proof refused:", str(exc)[:800], file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
